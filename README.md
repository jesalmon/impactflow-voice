# ImpactFlow Voice

Speech transcription and emotion recognition API using [SenseVoice-Small](https://github.com/FunAudioLLM/SenseVoice) from FunAudioLLM.

Accepts audio uploads or live PCM streams and returns time-stamped segments with transcribed text and detected emotion. Designed as a standalone prototype for integration into the ImpactFlow application.

## Endpoints

### `GET /health`

Returns model readiness status.

```json
{"status": "ok", "model": "SenseVoice-Small"}
```

Returns `503` while models are loading.

### `POST /analyze`

Upload a complete audio file and receive all segments at once.

**Accepted formats:** WAV, MP3, M4A, FLAC

```bash
curl -X POST http://localhost:8001/analyze \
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

### `WebSocket /ws/analyze`

Stream audio in real time and receive segments as each utterance completes, without waiting for the full recording.

**Protocol:**
- Connect to `ws://localhost:8001/ws/analyze`
- Send binary frames of raw **16-bit PCM at 16 kHz mono** (little-endian)
- Send the text message `"end"` when done to flush any remaining audio
- Receive JSON segment objects as speech is detected (same schema as `/analyze`)

**Python example** (requires `websockets` and `soundfile`):

```python
import asyncio, json, numpy as np, soundfile as sf, websockets

async def stream(path):
    audio, sr = sf.read(path, dtype="int16", always_2d=False)
    # Resample / downmix to 16 kHz mono if needed before sending
    pcm = audio.tobytes()

    async with websockets.connect("ws://localhost:8001/ws/analyze") as ws:
        chunk = 4096  # bytes per frame (~128 ms)
        for i in range(0, len(pcm), chunk):
            await ws.send(pcm[i : i + chunk])
        await ws.send("end")
        async for msg in ws:
            print(json.loads(msg))

asyncio.run(stream("recording.wav"))
```

**Emotion values:** `happy`, `sad`, `angry`, `fearful`, `disgusted`, `surprised`, `neutral`, `unknown`

> Speaker labels are placeholders — diarization is not yet implemented.

## Setup

### Local (Python)

**Requires Python 3.10+ and ~2 GB disk for model weights (downloaded on first run).**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

```bash
uvicorn main:app --port 8001
```

Models load at startup (~10–30s on first run while weights download, ~10s thereafter). Watch for:

```
INFO  Models loaded in 8.7s
INFO  Application startup complete.
```

### Docker (GPU)

**Requires Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) for GPU access.**

Model weights are baked into the image at build time, so container startup is fast (~10s).

```bash
docker compose up --build
```

The service binds to `127.0.0.1:8001` only — intended to sit behind a reverse proxy that handles external TLS. To build the image without Compose:

```bash
docker build -t impactflow-voice .
docker run --gpus all -p 127.0.0.1:8001:8001 impactflow-voice
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Tests mock both FunASR models — no GPU or model download required.

## How It Works

**File upload (`/analyze`):**
1. Audio is resampled to 16 kHz mono via librosa.
2. A standalone `fsmn-vad` model identifies speech boundaries and records timestamps.
3. `SenseVoice-Small` transcribes each segment with `merge_vad=False`, emitting one inline language tag per VAD chunk.
4. Language tags are split and zipped with VAD timestamps to produce the final segments.

**Live stream (`/ws/analyze`):**
1. Incoming PCM frames are buffered and accumulated into a numpy array.
2. After each second of new audio, VAD runs on the full buffer to detect completed utterances (segments followed by ≥ 300 ms of silence).
3. Each completed utterance is extracted, written to a temp file, and passed to SenseVoice.
4. The resulting segment JSON is sent back to the client immediately — before the stream ends.
5. On `"end"`, any remaining audio is force-flushed and processed.

SenseVoice does not output word-level timestamps. All timing comes from the standalone VAD pass.
