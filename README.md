# ImpactFlow Voice

Speech transcription and emotion recognition API using [SenseVoice-Small](https://github.com/FunAudioLLM/SenseVoice) from FunAudioLLM.

Accepts audio uploads and returns time-stamped segments with transcribed text and detected emotion. Designed as a standalone prototype for integration into the ImpactFlow application.

## Endpoints

### `GET /health`

Returns model readiness status.

```json
{"status": "ok", "model": "SenseVoice-Small"}
```

Returns `503` while models are loading.

### `POST /analyze`

Upload an audio file and receive segmented transcription with emotion.

**Accepted formats:** WAV, MP3, M4A, FLAC

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@recording.wav"
```

**Response:**

```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 6.0,
      "speaker": "Speaker_1",
      "emotion": "neutral",
      "text": "I just got out of the most frustrating meeting."
    },
    {
      "start": 6.35,
      "end": 10.3,
      "speaker": "Speaker_1",
      "emotion": "happy",
      "text": "Want to grab a coffee and decompress?"
    }
  ]
}
```

**Emotion values:** `happy`, `sad`, `angry`, `fearful`, `disgusted`, `surprised`, `neutral`, `unknown`

> Speaker labels are placeholders — diarization is not yet implemented.

## Setup

**Requires Python 3.10+ and ~2 GB disk for model weights (downloaded on first run).**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
uvicorn main:app --port 8000
```

Models load at startup (~10–30s on first run while weights download, ~10s thereafter). Watch for:

```
INFO  Models loaded in 8.7s
INFO  Application startup complete.
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Tests mock both FunASR models — no GPU or model download required.

## How It Works

1. Audio is resampled to 16 kHz mono via librosa.
2. A standalone `fsmn-vad` model segments speech and records timestamps.
3. `SenseVoice-Small` transcribes each segment with `merge_vad=False`, emitting one inline language tag per VAD chunk.
4. Language tags are split and zipped with VAD timestamps to produce the final segments.

SenseVoice does not output word-level timestamps. All timing comes from the standalone VAD pass.
