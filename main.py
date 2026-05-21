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
from fastapi.responses import JSONResponse

logging.basicConfig(
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

EMOTION_TAG_RE = re.compile(
    r"<\|(HAPPY|SAD|ANGRY|FEARFUL|DISGUSTED|SURPRISED|NEUTRAL)\|>"
)
STRIP_TAGS_RE = re.compile(r"<\|[^|]+\|>")
ACCEPTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac"}
LANG_TAG_RE = re.compile(r"<\|(?:en|zh|ja|ko|yue|nospeech)\|>")
SAMPLE_RATE = 16_000
WS_SILENCE_MARGIN_MS = 300  # trailing silence before a VAD segment is considered done
WS_VAD_INTERVAL = SAMPLE_RATE  # re-run VAD after this many new samples

model = None
vad_model = None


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
            language="auto",
            use_itn=True,
            batch_size_s=60,
            merge_vad=False,
        )
        elapsed = time.time() - t0
        segments = parse_sensevoice_result(result, vad_boundaries)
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
                        input=seg_path, cache={}, language="auto",
                        use_itn=True, batch_size_s=60, merge_vad=False,
                    )
                    text = result[0].get("text", "") if result else ""
                    chunks = [c.strip() for c in LANG_TAG_RE.split(text) if c.strip()]
                    for chunk in chunks:
                        await websocket.send_json({
                            "start": round(start_ms / 1000, 3),
                            "end": round(end_ms / 1000, 3),
                            "speaker": "Speaker_1",
                            "emotion": parse_emotion(chunk),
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
