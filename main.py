import io
import logging
import re
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import librosa
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile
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
SAMPLE_RATE = 16_000

model = None


def parse_emotion(text: str) -> str:
    match = EMOTION_TAG_RE.search(text)
    if not match:
        return "unknown"
    return match.group(1).lower()


def strip_tags(text: str) -> str:
    return STRIP_TAGS_RE.sub("", text).strip()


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
    global model
    from funasr import AutoModel

    t0 = time.time()
    logger.info("Loading SenseVoice-Small...")
    try:
        model = AutoModel(
            model="iic/SenseVoiceSmall",
            trust_remote_code=True,
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device="cpu",
        )
    except Exception:
        logger.exception("Model failed to load — server will not serve inference requests")
        raise
    logger.info(f"Model loaded in {time.time() - t0:.1f}s")
    yield
    model = None


app = FastAPI(title="ImpactFlow Voice", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    if model is None:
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

    if model is None:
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
        result = model.generate(
            input=tmp_path,
            cache={},
            language="auto",
            use_itn=True,
            batch_size_s=60,
            merge_vad=True,
            merge_length_s=15,
        )
        elapsed = time.time() - t0
        segments = parse_segments(result)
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
