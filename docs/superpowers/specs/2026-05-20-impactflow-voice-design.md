# ImpactFlow Voice — Speech Emotion Recognition API Design

**Date:** 2026-05-20  
**Status:** Approved  
**Scope:** Standalone FastAPI prototype for real-time speech emotion recognition with transcription

---

## Overview

A single-file FastAPI service that accepts audio uploads and returns sentence-level segments with transcription, emotion labels, and timestamps. Uses the SenseVoice-Small model via FunASR's pipeline. Designed as a standalone prototype that will eventually integrate into the existing ImpactFlow FastAPI/SQLite application.

---

## Architecture

### Files

```
ImpactflowVoice/
├── main.py           # Entire application
└── requirements.txt  # All dependencies
```

### Startup / Lifecycle

FunASR's `AutoModel` loads SenseVoice-Small once at startup via FastAPI's `lifespan` context manager into a module-level variable. If the model fails to load, the exception is re-raised and the app does not start — a server without the model is useless and should fail loudly.

### Request Flow — `POST /analyze`

1. Receive uploaded file via `multipart/form-data` (`file` field)
2. Validate file extension (WAV, MP3, M4A, FLAC); return `400` for unsupported formats
3. Load audio bytes with `librosa` → resample to 16kHz → convert to mono → write to temp file
4. Call `model.generate()` with `language="auto"`, `use_itn=True`
5. Parse each result segment: strip emotion tags (e.g. `<|angry|>`) from text, extract emotion label and start/end timestamps
6. Normalize timestamps to seconds (FunASR sometimes returns milliseconds)
7. Return `{"segments": [...]}` JSON
8. Clean up temp file (always, even on exception)

### CORS

Allow all origins (`*`) for prototype use. Tighten when integrating into ImpactFlow.

---

## API Contract

### `GET /health`

Returns model readiness.

**`200 OK`** (model loaded):
```json
{"status": "ok", "model": "SenseVoice-Small"}
```

**`503 Service Unavailable`** (model not yet ready):
```json
{"status": "loading"}
```

---

### `POST /analyze`

Accepts: `multipart/form-data` with field `file`  
Accepted formats: WAV, MP3, M4A, FLAC  
Auto-converts to 16kHz mono before inference.

**`200 OK`**:
```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 2.4,
      "speaker": "Speaker_1",
      "emotion": "angry",
      "text": "the transcribed words here"
    }
  ]
}
```

**Fields:**

| Field | Type | Notes |
|-------|------|-------|
| `start` | float | Segment start in seconds |
| `end` | float | Segment end in seconds |
| `speaker` | string | Always `"Speaker_1"` (placeholder for future diarization) |
| `emotion` | string | See emotion values below |
| `text` | string | Transcribed text, emotion tags stripped |

**Emotion values:** `happy`, `sad`, `angry`, `fearful`, `disgusted`, `surprised`, `neutral`, `unknown`

`unknown` is the fallback when no emotion tag is present in the FunASR output.

**Error responses:**

| Code | Condition |
|------|-----------|
| `400` | Unsupported file format |
| `422` | `file` field missing from upload |
| `500` | Inference failure (logged with traceback) |

---

## Error Handling

- **Model load failure**: Re-raise at startup — app will not start. Logged at ERROR level.
- **Audio decode failure**: Catch `librosa` exceptions → `400` with descriptive message.
- **Inference failure**: Catch all exceptions from `model.generate()` → log full traceback at ERROR → return `500` with `{"detail": "Inference failed"}`.
- **Temp file cleanup**: Always cleaned up via `finally` block, regardless of outcome.

---

## Logging

Python stdlib `logging` at INFO level. Format:

```
YYYY-MM-DD HH:MM:SS LEVEL  message
```

Key log events:
- Model loaded (includes elapsed time)
- Request received (file format, audio duration)
- Inference complete (elapsed time, segment count)
- Any ERROR with full traceback

---

## Dependencies (requirements.txt)

```
fastapi
uvicorn[standard]
python-multipart
funasr
librosa
soundfile
torch
numpy
```

Note: `torch` is a transitive dependency of FunASR but listed explicitly for clarity. `soundfile` is required by `librosa` for writing audio.

---

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Speaker field | `"Speaker_1"` constant | SenseVoice has no diarization; placeholder preserves schema for future integration |
| Segmentation | Sentence-level (FunASR default) | Natural granularity for conversation analysis |
| Audio conversion | `librosa` auto-resample | Transparent to caller; handles real-world uploads gracefully |
| Architecture | Pure FunASR pipeline | Single model call handles VAD, segmentation, transcription, and emotion in one pass |

---

## Future Integration Notes

When integrating into ImpactFlow:
- Replace `"Speaker_1"` constant with output from a diarization model (e.g., `pyannote-audio`)
- Wire `/analyze` as a dependency of the ImpactFlow session recording flow
- Add auth (API key or session token) before exposing to the internet
- Consider async inference with a task queue (Celery/ARQ) for longer recordings
