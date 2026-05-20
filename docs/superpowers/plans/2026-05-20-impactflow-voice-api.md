# ImpactFlow Voice API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone FastAPI service that accepts audio uploads and returns sentence-level transcription segments with emotion labels using SenseVoice-Small.

**Architecture:** Single `main.py` with FunASR's `AutoModel` loaded once at startup via the `lifespan` context manager. Audio is preprocessed to 16kHz mono WAV via `librosa`, passed to SenseVoice, and FunASR's tagged output is parsed into clean JSON segments. `funasr` is imported lazily inside `lifespan` so tests can mock it without the module being loaded at import time.

**Tech Stack:** FastAPI, FunASR (SenseVoice-Small + fsmn-vad), librosa, soundfile, pytest, httpx

**Spec:** `docs/superpowers/specs/2026-05-20-impactflow-voice-design.md`

---

## File Map

| File | Purpose |
|------|---------|
| `main.py` | Entire application — constants, helpers, lifespan, endpoints |
| `requirements.txt` | Runtime dependencies |
| `requirements-dev.txt` | Test dependencies (extends requirements.txt) |
| `tests/__init__.py` | Empty — marks tests as a package |
| `tests/conftest.py` | Shared pytest fixtures (mocked TestClient) |
| `tests/test_parsing.py` | Unit tests for `parse_emotion` and `strip_tags` |
| `tests/test_segments.py` | Unit tests for `parse_segments` |
| `tests/test_audio.py` | Unit tests for `preprocess_audio` |
| `tests/test_health.py` | Integration tests for `GET /health` |
| `tests/test_analyze.py` | Integration tests for `POST /analyze` |

---

## FunASR Output Format Reference

SenseVoice with VAD returns a list of segment dicts. Each has:

```python
{
    "key": "filename",
    "text": "<|en|><|NEUTRAL|><|Speech|><|woitn|>Hello world",
    "timestamp": [[0, 300], [300, 600]]  # word-level [start_ms, end_ms]
}
```

- Emotion is an uppercase tag: `<|HAPPY|>`, `<|SAD|>`, `<|ANGRY|>`, `<|FEARFUL|>`, `<|DISGUSTED|>`, `<|SURPRISED|>`, `<|NEUTRAL|>`
- Segment start = `timestamp[0][0] / 1000.0` seconds
- Segment end = `timestamp[-1][1] / 1000.0` seconds

---

## Task 1: Create dependency files and install

**Files:**
- Create: `requirements.txt`
- Create: `requirements-dev.txt`

- [ ] **Step 1: Write requirements.txt**

```text
fastapi>=0.111.0
uvicorn[standard]>=0.29.0
python-multipart>=0.0.9
funasr>=1.1.0
librosa>=0.10.0
soundfile>=0.12.0
torch>=2.1.0
numpy>=1.24.0
```

- [ ] **Step 2: Write requirements-dev.txt**

```text
-r requirements.txt
pytest>=8.0.0
httpx>=0.27.0
```

- [ ] **Step 3: Install dependencies**

```bash
pip install -r requirements-dev.txt
```

Expected: all packages installed with no errors. (First-time FunASR + torch install can take several minutes.)

- [ ] **Step 4: Commit**

```bash
git init
git add requirements.txt requirements-dev.txt
git commit -m "chore: add dependency files"
```

---

## Task 2: Scaffold main.py with text-parsing utilities (TDD)

SenseVoice embeds emotion and language as bracketed tags in the transcribed text. Two functions handle this: `parse_emotion` extracts the emotion label, `strip_tags` removes all tags to yield clean text.

**Files:**
- Create: `main.py`
- Create: `tests/__init__.py`
- Create: `tests/test_parsing.py`

- [ ] **Step 1: Create tests/__init__.py**

Create `tests/__init__.py` as an empty file.

- [ ] **Step 2: Write failing tests for parse_emotion and strip_tags**

Create `tests/test_parsing.py`:

```python
import pytest
from main import parse_emotion, strip_tags


# --- parse_emotion ---

def test_parse_emotion_neutral():
    assert parse_emotion("<|en|><|NEUTRAL|><|Speech|><|woitn|>Hello") == "neutral"


def test_parse_emotion_happy():
    assert parse_emotion("<|HAPPY|>Great job") == "happy"


def test_parse_emotion_angry():
    assert parse_emotion("<|zh|><|ANGRY|><|Speech|>不行") == "angry"


def test_parse_emotion_returns_unknown_when_no_tag():
    assert parse_emotion("plain text with no tags") == "unknown"


def test_parse_emotion_returns_unknown_when_empty():
    assert parse_emotion("") == "unknown"


# --- strip_tags ---

def test_strip_tags_removes_all_bracketed_tags():
    assert strip_tags("<|en|><|NEUTRAL|><|Speech|><|woitn|>Hello world") == "Hello world"


def test_strip_tags_no_tags():
    assert strip_tags("plain text") == "plain text"


def test_strip_tags_trims_whitespace():
    assert strip_tags("<|HAPPY|>  Good morning  ") == "Good morning"
```

- [ ] **Step 3: Run tests — expect ImportError**

```bash
pytest tests/test_parsing.py -v
```

Expected: ERROR — `ModuleNotFoundError: No module named 'main'`

- [ ] **Step 4: Create main.py with the skeleton and both parsing functions**

Create `main.py`:

```python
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
```

- [ ] **Step 5: Run tests — expect all PASS**

```bash
pytest tests/test_parsing.py -v
```

Expected: 8 passed

- [ ] **Step 6: Commit**

```bash
git add main.py tests/__init__.py tests/test_parsing.py
git commit -m "feat: add SenseVoice text tag parsing utilities"
```

---

## Task 3: Add segment builder (TDD)

`parse_segments` converts FunASR's raw result list into the response schema. Timestamps are in milliseconds and are converted to seconds.

**Files:**
- Modify: `main.py` — append `parse_segments` after `strip_tags`
- Create: `tests/test_segments.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_segments.py`:

```python
from main import parse_segments


def test_single_segment_fields():
    result = [
        {
            "text": "<|en|><|NEUTRAL|><|Speech|><|woitn|>Hello world",
            "timestamp": [[0, 300], [300, 600]],
        }
    ]
    segments = parse_segments(result)
    assert len(segments) == 1
    seg = segments[0]
    assert seg["start"] == 0.0
    assert seg["end"] == 0.6
    assert seg["emotion"] == "neutral"
    assert seg["text"] == "Hello world"
    assert seg["speaker"] == "Speaker_1"


def test_multiple_segments():
    result = [
        {"text": "<|HAPPY|>Great!", "timestamp": [[0, 500]]},
        {"text": "<|ANGRY|>Stop it now", "timestamp": [[600, 800], [800, 1000]]},
    ]
    segments = parse_segments(result)
    assert len(segments) == 2
    assert segments[0]["emotion"] == "happy"
    assert segments[0]["start"] == 0.0
    assert segments[0]["end"] == 0.5
    assert segments[1]["emotion"] == "angry"
    assert segments[1]["start"] == 0.6
    assert segments[1]["end"] == 1.0


def test_empty_timestamps_fall_back_to_zero():
    result = [{"text": "<|NEUTRAL|>hello", "timestamp": []}]
    segments = parse_segments(result)
    assert segments[0]["start"] == 0.0
    assert segments[0]["end"] == 0.0


def test_missing_emotion_tag_returns_unknown():
    result = [{"text": "no emotion here", "timestamp": [[0, 200]]}]
    segments = parse_segments(result)
    assert segments[0]["emotion"] == "unknown"


def test_speaker_is_always_speaker_1():
    result = [{"text": "<|HAPPY|>Hi", "timestamp": [[0, 100]]}]
    segments = parse_segments(result)
    assert segments[0]["speaker"] == "Speaker_1"
```

- [ ] **Step 2: Run tests — expect FAILED**

```bash
pytest tests/test_segments.py -v
```

Expected: FAILED — `ImportError: cannot import name 'parse_segments' from 'main'`

- [ ] **Step 3: Add parse_segments to main.py**

Append after `strip_tags` in `main.py`:

```python
def parse_segments(result: list) -> list:
    segments = []
    for item in result:
        text_raw = item.get("text", "")
        timestamps = item.get("timestamp", [])
        start = round(timestamps[0][0] / 1000.0, 3) if timestamps else 0.0
        end = round(timestamps[-1][1] / 1000.0, 3) if timestamps else 0.0
        segments.append(
            {
                "start": start,
                "end": end,
                "speaker": "Speaker_1",
                "emotion": parse_emotion(text_raw),
                "text": strip_tags(text_raw),
            }
        )
    return segments
```

- [ ] **Step 4: Run segment tests — expect all PASS**

```bash
pytest tests/test_segments.py -v
```

Expected: 5 passed

- [ ] **Step 5: Run all tests so far**

```bash
pytest tests/test_parsing.py tests/test_segments.py -v
```

Expected: 13 passed

- [ ] **Step 6: Commit**

```bash
git add main.py tests/test_segments.py
git commit -m "feat: add FunASR segment parser"
```

---

## Task 4: Add audio preprocessing (TDD)

`preprocess_audio` accepts raw file bytes, resamples to 16kHz mono using `librosa`, writes a temp WAV, and returns its path. The caller is responsible for deleting the file.

**Files:**
- Modify: `main.py` — append `preprocess_audio` after `parse_segments`
- Create: `tests/test_audio.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_audio.py`:

```python
import io
import os

import numpy as np
import pytest
import soundfile as sf

from main import preprocess_audio


def _make_wav_bytes(sample_rate: int = 44100, channels: int = 2, duration: float = 0.5) -> bytes:
    n = int(sample_rate * duration)
    audio = np.zeros((n, channels) if channels > 1 else n, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV")
    return buf.getvalue()


def test_returns_path_to_existing_file():
    data = _make_wav_bytes()
    path = preprocess_audio(data)
    assert os.path.exists(path)
    os.unlink(path)


def test_output_is_16khz():
    data = _make_wav_bytes(sample_rate=44100)
    path = preprocess_audio(data)
    _, sr = sf.read(path)
    os.unlink(path)
    assert sr == 16000


def test_output_is_mono():
    data = _make_wav_bytes(channels=2)
    path = preprocess_audio(data)
    audio, _ = sf.read(path)
    os.unlink(path)
    assert audio.ndim == 1


def test_already_16khz_mono_passes_through():
    data = _make_wav_bytes(sample_rate=16000, channels=1)
    path = preprocess_audio(data)
    audio, sr = sf.read(path)
    os.unlink(path)
    assert sr == 16000
    assert audio.ndim == 1
```

- [ ] **Step 2: Run tests — expect FAILED**

```bash
pytest tests/test_audio.py -v
```

Expected: FAILED — `ImportError: cannot import name 'preprocess_audio' from 'main'`

- [ ] **Step 3: Add preprocess_audio to main.py**

Append after `parse_segments` in `main.py`:

```python
def preprocess_audio(data: bytes) -> str:
    audio, _ = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.close()
    sf.write(tmp_path, audio, SAMPLE_RATE)
    return tmp_path
```

- [ ] **Step 4: Run audio tests — expect all PASS**

```bash
pytest tests/test_audio.py -v
```

Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_audio.py
git commit -m "feat: add audio preprocessing (resample + mono conversion)"
```

---

## Task 5: Add FastAPI app, lifespan, and /health endpoint (TDD)

The `lifespan` context manager loads SenseVoice-Small at startup. `funasr` is imported inside `lifespan` (not at module level) so tests can mock it without the real library being invoked at import time.

**Files:**
- Modify: `main.py` — append lifespan, app, CORS, /health after `preprocess_audio`
- Create: `tests/conftest.py`
- Create: `tests/test_health.py`

- [ ] **Step 1: Write conftest.py with shared fixture**

Create `tests/conftest.py`:

```python
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def mock_model():
    return MagicMock()


@pytest.fixture
def client(mock_model):
    """TestClient with FunASR model mocked — lifespan runs but skips real model download."""
    with patch("funasr.AutoModel", return_value=mock_model):
        from main import app
        with TestClient(app) as c:
            yield c
```

- [ ] **Step 2: Write failing tests for /health**

Create `tests/test_health.py`:

```python
import main as main_module
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


def test_health_returns_ok_when_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "SenseVoice-Small"}


def test_health_returns_503_when_model_none(client):
    original = main_module.model
    main_module.model = None
    response = client.get("/health")
    main_module.model = original
    assert response.status_code == 503
    assert response.json() == {"status": "loading"}
```

- [ ] **Step 3: Run tests — expect FAILED**

```bash
pytest tests/test_health.py -v
```

Expected: FAILED — `app` not defined in main yet

- [ ] **Step 4: Append lifespan, app, CORS, and /health to main.py**

Append after `preprocess_audio` in `main.py`:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    from funasr import AutoModel

    t0 = time.time()
    logger.info("Loading SenseVoice-Small...")
    model = AutoModel(
        model="iic/SenseVoiceSmall",
        trust_remote_code=True,
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device="cpu",
    )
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
def health():
    if model is None:
        return JSONResponse(status_code=503, content={"status": "loading"})
    return {"status": "ok", "model": "SenseVoice-Small"}
```

- [ ] **Step 5: Run health tests — expect PASS**

```bash
pytest tests/test_health.py -v
```

Expected: 2 passed

- [ ] **Step 6: Commit**

```bash
git add main.py tests/conftest.py tests/test_health.py
git commit -m "feat: add FastAPI app with model loading and /health endpoint"
```

---

## Task 6: Add /analyze endpoint (TDD)

**Files:**
- Modify: `main.py` — append `/analyze` route after `/health`
- Create: `tests/test_analyze.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_analyze.py`:

```python
import io

import numpy as np
import soundfile as sf


def _make_wav_bytes() -> bytes:
    audio = np.zeros(16000, dtype=np.float32)  # 1s silence at 16kHz mono
    buf = io.BytesIO()
    sf.write(buf, audio, 16000, format="WAV")
    return buf.getvalue()


def test_analyze_happy_path(client, mock_model):
    mock_model.generate.return_value = [
        {
            "text": "<|en|><|NEUTRAL|><|Speech|><|woitn|>Hello world",
            "timestamp": [[0, 300], [300, 600]],
        }
    ]
    response = client.post(
        "/analyze",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 200
    body = response.json()
    assert "segments" in body
    assert len(body["segments"]) == 1
    seg = body["segments"][0]
    assert seg["speaker"] == "Speaker_1"
    assert seg["emotion"] == "neutral"
    assert seg["text"] == "Hello world"
    assert seg["start"] == 0.0
    assert seg["end"] == 0.6


def test_analyze_multiple_segments(client, mock_model):
    mock_model.generate.return_value = [
        {"text": "<|HAPPY|>First sentence.", "timestamp": [[0, 500]]},
        {"text": "<|ANGRY|>Second sentence!", "timestamp": [[600, 1000], [1000, 1500]]},
    ]
    response = client.post(
        "/analyze",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 200
    segs = response.json()["segments"]
    assert len(segs) == 2
    assert segs[0]["emotion"] == "happy"
    assert segs[1]["emotion"] == "angry"


def test_analyze_rejects_unsupported_extension(client, mock_model):
    response = client.post(
        "/analyze",
        files={"file": ("audio.txt", b"not audio", "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported format" in response.json()["detail"]


def test_analyze_calls_model_with_correct_kwargs(client, mock_model):
    mock_model.generate.return_value = [
        {"text": "<|NEUTRAL|>Hi", "timestamp": [[0, 200]]}
    ]
    client.post(
        "/analyze",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
    )
    call_kwargs = mock_model.generate.call_args.kwargs
    assert call_kwargs["language"] == "auto"
    assert call_kwargs["use_itn"] is True
    assert call_kwargs["merge_vad"] is True


def test_analyze_returns_500_on_inference_error(client, mock_model):
    mock_model.generate.side_effect = RuntimeError("GPU out of memory")
    response = client.post(
        "/analyze",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "Inference failed"
```

- [ ] **Step 2: Run tests — expect FAILED**

```bash
pytest tests/test_analyze.py -v
```

Expected: FAILED — `/analyze` not defined

- [ ] **Step 3: Append /analyze endpoint to main.py**

Append after the `/health` endpoint in `main.py`:

```python
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ACCEPTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{ext}'. Accepted: wav, mp3, m4a, flac.",
        )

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
```

- [ ] **Step 4: Run all tests — expect all PASS**

```bash
pytest tests/ -v
```

Expected: all tests pass (should be 20 total)

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_analyze.py
git commit -m "feat: add /analyze endpoint with inference and error handling"
```

---

## Task 7: Smoke test against real model

This task verifies the full pipeline works with actual FunASR model download and inference. Requires internet access on first run (model downloads ~300MB).

**Files:** none — read-only verification

- [ ] **Step 1: Start the server**

```bash
uvicorn main:app --reload --port 8000
```

Expected log output (first run downloads model — can take several minutes):
```
2026-05-20 10:00:00 INFO     Loading SenseVoice-Small...
2026-05-20 10:00:45 INFO     Model loaded in 44.2s
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

- [ ] **Step 2: Verify /health**

In a new terminal:
```bash
curl -s http://localhost:8000/health | python3 -m json.tool
```

Expected:
```json
{
    "status": "ok",
    "model": "SenseVoice-Small"
}
```

- [ ] **Step 3: Test /analyze with a WAV file**

```bash
curl -s -X POST http://localhost:8000/analyze \
  -F "file=@/path/to/your/audio.wav" | python3 -m json.tool
```

Expected: JSON with `segments` array. Each item has `start`, `end`, `speaker` (`"Speaker_1"`), `emotion` (one of the 8 valid values), and `text`.

- [ ] **Step 4: Test rejection of unsupported format**

```bash
curl -s -X POST http://localhost:8000/analyze \
  -F "file=@/path/to/any/file.txt" | python3 -m json.tool
```

Expected:
```json
{
    "detail": "Unsupported format '.txt'. Accepted: wav, mp3, m4a, flac."
}
```

- [ ] **Step 5: Final commit**

```bash
git add .
git commit -m "feat: complete standalone ImpactFlow Voice API"
```

---

## Self-Review Checklist

- [x] **requirements.txt** → Task 1
- [x] **parse_emotion** → Task 2 (tested: neutral, happy, angry, unknown, empty)
- [x] **strip_tags** → Task 2 (tested: full tag string, no tags, whitespace trim)
- [x] **parse_segments** → Task 3 (tested: single, multiple, empty timestamps, unknown emotion, Speaker_1 constant)
- [x] **preprocess_audio** → Task 4 (tested: returns path, 16kHz output, mono output, passthrough)
- [x] **lifespan model load** → Task 5
- [x] **CORS** → Task 5
- [x] **GET /health 200** → Task 5
- [x] **GET /health 503** → Task 5
- [x] **POST /analyze happy path** → Task 6
- [x] **POST /analyze multiple segments** → Task 6
- [x] **POST /analyze 400 bad format** → Task 6
- [x] **POST /analyze model kwargs verification** → Task 6
- [x] **POST /analyze 500 on inference error** → Task 6
- [x] **Temp file cleanup in finally block** → Task 6 code
- [x] **Logging format** → main.py skeleton (Task 2)
- [x] **Smoke test** → Task 7
