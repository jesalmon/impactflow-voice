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
