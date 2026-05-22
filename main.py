import asyncio
import io
import logging
import re
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

logging.basicConfig(
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

EMOTION_TAG_RE = re.compile(
    r"<\|(HAPPY|SAD|ANGRY|FEARFUL|DISGUSTED|SURPRISED|NEUTRAL)\|>", re.IGNORECASE
)
STRIP_TAGS_RE = re.compile(r"<\|[^|]+\|>")
ACCEPTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac"}
LANG_TAG_RE = re.compile(r"<\|(?:en|zh|ja|ko|yue|nospeech)\|>")
SAMPLE_RATE = 16_000
LANGUAGE = "en"  # set to "auto" for multilingual, or "zh", "ja", "ko", etc.
WS_SILENCE_MARGIN_MS = 300  # trailing silence before a VAD segment is considered done
WS_VAD_INTERVAL = SAMPLE_RATE  # re-run VAD after this many new samples

model = None
vad_model = None


def _speaker_embedding(audio: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40)
    delta = librosa.feature.delta(mfcc)
    vec = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1),
                          delta.mean(axis=1), delta.std(axis=1)])
    norm = np.linalg.norm(vec)
    return vec / (norm + 1e-8)


class SpeakerTracker:
    """Per-session speaker tracker using MFCC cosine similarity."""

    _THRESHOLD = 0.92
    _MIN_SAMPLES = SAMPLE_RATE // 2  # 0.5 s minimum for a reliable embedding

    def __init__(self):
        self._speakers: list[tuple[np.ndarray, str]] = []
        self._count = 0

    def assign(self, audio: np.ndarray) -> str:
        if len(audio) < self._MIN_SAMPLES:
            return self._speakers[-1][1] if self._speakers else "Speaker_1"
        try:
            emb = _speaker_embedding(audio)
        except Exception:
            return self._speakers[-1][1] if self._speakers else "Speaker_1"
        if not self._speakers:
            return self._new(emb)
        sims = [float(np.dot(emb, e)) for e, _ in self._speakers]
        best = int(np.argmax(sims))
        if sims[best] >= self._THRESHOLD:
            return self._speakers[best][1]
        return self._new(emb)

    def _new(self, emb: np.ndarray) -> str:
        self._count += 1
        label = f"Speaker_{self._count}"
        self._speakers.append((emb, label))
        return label


def parse_emotion(text: str) -> str:
    match = EMOTION_TAG_RE.search(text)
    if not match:
        return "unknown"
    return match.group(1).lower()


def strip_tags(text: str) -> str:
    return STRIP_TAGS_RE.sub("", text).strip()


def parse_sensevoice_result(result: list, vad_boundaries: list) -> list:
    """Parse SenseVoice output into segments using standalone VAD boundaries for timestamps.

    SenseVoice encodes all VAD chunks inline in a single text string, separated by
    language tags like <|en|>. We split on those tags and zip with VAD timestamps.
    """
    if not result:
        return []
    combined_text = result[0].get("text", "")
    chunks = [c.strip() for c in LANG_TAG_RE.split(combined_text) if c.strip()]
    segments = []
    for i, chunk in enumerate(chunks):
        start = round(vad_boundaries[i][0] / 1000.0, 3) if i < len(vad_boundaries) else 0.0
        end = round(vad_boundaries[i][1] / 1000.0, 3) if i < len(vad_boundaries) else 0.0
        segments.append(
            {
                "start": start,
                "end": end,
                "speaker": "Speaker_1",  # placeholder — diarization not yet implemented
                "emotion": parse_emotion(chunk),
                "text": strip_tags(chunk),
            }
        )
    return segments


def parse_segments(result: list) -> list:
    segments = []
    for item in result:
        text_raw = item.get("text", "")
        timestamps = item.get("timestamp", [])
        start = round(timestamps[0][0] / 1000.0, 3) if timestamps and len(timestamps[0]) >= 1 else 0.0
        end = round(timestamps[-1][1] / 1000.0, 3) if timestamps and len(timestamps[-1]) >= 2 else 0.0
        segments.append(
            {
                "start": start,
                "end": end,
                "speaker": "Speaker_1",  # placeholder — diarization not yet implemented
                "emotion": parse_emotion(text_raw),
                "text": strip_tags(text_raw),
            }
        )
    return segments


def preprocess_audio(data: bytes) -> str:
    audio, _ = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.close()
    try:
        sf.write(tmp_path, audio, SAMPLE_RATE)
    except Exception:
        Path(tmp_path).unlink(missing_ok=True)
        raise
    return tmp_path


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, vad_model
    from funasr import AutoModel

    t0 = time.time()
    logger.info("Loading SenseVoice-Small + fsmn-vad...")
    try:
        model = AutoModel(
            model="iic/SenseVoiceSmall",
            trust_remote_code=True,
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device="cpu",
        )
        vad_model = AutoModel(model="fsmn-vad", disable_update=True)
    except Exception:
        logger.exception("Model failed to load — server will not serve inference requests")
        raise
    logger.info(f"Models loaded in {time.time() - t0:.1f}s")
    yield
    model = None
    vad_model = None


app = FastAPI(title="ImpactFlow Voice", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/test_stream.html", include_in_schema=False)
async def test_stream():
    return FileResponse(Path(__file__).parent / "test_stream.html", media_type="text/html")


@app.get("/health")
async def health():
    if model is None or vad_model is None:
        return JSONResponse(status_code=503, content={"status": "loading"})
    return {"status": "ok", "model": "SenseVoice-Small"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ACCEPTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{ext}'. Accepted: wav, mp3, m4a, flac.",
        )

    if model is None or vad_model is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    logger.info(f"/analyze — file={file.filename}, content_type={file.content_type}")
    data = await file.read()

    tmp_path = None
    try:
        try:
            tmp_path = preprocess_audio(data)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Audio decode failed: {exc}"
            ) from exc

        t0 = time.time()
        vad_result = vad_model.generate(input=tmp_path, cache={})
        vad_boundaries = vad_result[0].get("value", []) if vad_result else []

        result = model.generate(
            input=tmp_path,
            cache={},
            language=LANGUAGE,
            use_itn=True,
            batch_size_s=60,
            merge_vad=False,
        )
        elapsed = time.time() - t0
        segments = parse_sensevoice_result(result, vad_boundaries)

        # Speaker assignment
        tracker = SpeakerTracker()
        audio, _ = sf.read(tmp_path)
        for seg, (start_ms, end_ms) in zip(segments, vad_boundaries):
            s = int(start_ms / 1000 * SAMPLE_RATE)
            e = int(end_ms / 1000 * SAMPLE_RATE)
            seg["speaker"] = tracker.assign(audio[s:e])

        logger.info(f"/analyze — inference done in {elapsed:.1f}s, {len(segments)} segments")
        return {"segments": segments}

    except HTTPException:
        raise
    except Exception:
        logger.exception("/analyze — inference failed")
        raise HTTPException(status_code=500, detail="Inference failed")
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


@app.websocket("/ws/analyze")
async def ws_analyze(websocket: WebSocket):
    """Stream 16-bit PCM audio at 16 kHz mono; receive JSON segments as speech is detected.

    Send binary frames of raw PCM, then the text message "end" to flush the remainder.
    Results are emitted as each VAD segment completes rather than waiting for the whole file.
    """
    await websocket.accept()
    if model is None or vad_model is None:
        await websocket.close(code=1013, reason="Model not ready")
        return

    logger.info("/ws/analyze — client connected")

    tracker = SpeakerTracker()
    pcm_chunks: list[np.ndarray] = []
    processed_end_ms: float = 0.0
    samples_at_last_vad: int = 0

    async def flush(force: bool = False) -> None:
        nonlocal processed_end_ms, samples_at_last_vad
        if not pcm_chunks:
            return

        audio = np.concatenate(pcm_chunks)
        total_samples = len(audio)

        if not force and (total_samples - samples_at_last_vad) < WS_VAD_INTERVAL:
            return
        samples_at_last_vad = total_samples
        total_ms = total_samples / SAMPLE_RATE * 1000

        tmp_path = None
        try:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_path = tmp.name
            tmp.close()
            await asyncio.to_thread(sf.write, tmp_path, audio, SAMPLE_RATE)

            vad_result = await asyncio.to_thread(vad_model.generate, input=tmp_path, cache={})
            boundaries = vad_result[0].get("value", []) if vad_result else []

            for start_ms, end_ms in boundaries:
                if end_ms <= processed_end_ms:
                    continue
                if not force and total_ms - end_ms < WS_SILENCE_MARGIN_MS:
                    continue

                seg_audio = audio[
                    int(start_ms / 1000 * SAMPLE_RATE): int(end_ms / 1000 * SAMPLE_RATE)
                ]
                seg_path = None
                try:
                    seg_tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                    seg_path = seg_tmp.name
                    seg_tmp.close()
                    await asyncio.to_thread(sf.write, seg_path, seg_audio, SAMPLE_RATE)
                    result = await asyncio.to_thread(
                        model.generate,
                        input=seg_path, cache={}, language=LANGUAGE,
                        use_itn=True, batch_size_s=60, merge_vad=False,
                    )
                    item = result[0] if result else {}
                    text = item.get("text", "")
                    logger.info(f"/ws/analyze — raw result keys: {list(item.keys())!r}  text: {text!r}")
                    # Parse emotion from the full text before splitting — the emotion
                    # tag may appear before the language tag on short clips, which
                    # would be lost if we searched only within each split chunk.
                    emotion = parse_emotion(text)
                    if emotion == "unknown":
                        raw = item.get("emotion", "")
                        if raw:
                            emotion = raw.lower()
                    speaker = await asyncio.to_thread(tracker.assign, seg_audio)
                    chunks = [c.strip() for c in LANG_TAG_RE.split(text) if c.strip()]
                    for chunk in chunks:
                        await websocket.send_json({
                            "start": round(start_ms / 1000, 3),
                            "end": round(end_ms / 1000, 3),
                            "speaker": speaker,
                            "emotion": emotion,
                            "text": strip_tags(chunk),
                        })
                    processed_end_ms = end_ms
                finally:
                    if seg_path:
                        Path(seg_path).unlink(missing_ok=True)
        except Exception:
            logger.exception("/ws/analyze — flush failed")
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

    try:
        while True:
            msg = await websocket.receive()
            if "bytes" in msg:
                chunk = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                pcm_chunks.append(chunk)
                await flush()
            elif "text" in msg and msg["text"] == "end":
                await flush(force=True)
                break
    except WebSocketDisconnect:
        logger.info("/ws/analyze — client disconnected")
    except Exception:
        logger.exception("/ws/analyze — unexpected error")
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
