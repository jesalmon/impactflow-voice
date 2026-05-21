import io
import main as main_module

import numpy as np
import soundfile as sf


def _make_wav_bytes() -> bytes:
    audio = np.zeros(16000, dtype=np.float32)  # 1s silence at 16kHz mono
    buf = io.BytesIO()
    sf.write(buf, audio, 16000, format="WAV")
    return buf.getvalue()


def test_analyze_happy_path(client, mock_model, mock_vad):
    # SenseVoice combines all VAD chunks into one item with inline language tags
    mock_model.generate.return_value = [
        {"text": "<|en|><|NEUTRAL|><|Speech|><|withitn|>Hello world", "timestamp": []}
    ]
    mock_vad.generate.return_value = [{"key": "test", "value": [[0, 600]]}]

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


def test_analyze_multiple_segments(client, mock_model, mock_vad):
    # Multiple VAD chunks encoded inline, separated by language tags
    mock_model.generate.return_value = [
        {
            "text": (
                "<|en|><|HAPPY|><|Speech|><|withitn|>First sentence. "
                "<|en|><|ANGRY|><|Speech|><|withitn|>Second sentence!"
            ),
            "timestamp": [],
        }
    ]
    mock_vad.generate.return_value = [{"key": "test", "value": [[0, 500], [600, 1500]]}]

    response = client.post(
        "/analyze",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 200
    segs = response.json()["segments"]
    assert len(segs) == 2
    assert segs[0]["emotion"] == "happy"
    assert segs[0]["start"] == 0.0
    assert segs[0]["end"] == 0.5
    assert segs[1]["emotion"] == "angry"
    assert segs[1]["start"] == 0.6
    assert segs[1]["end"] == 1.5


def test_analyze_rejects_unsupported_extension(client, mock_model, mock_vad):
    response = client.post(
        "/analyze",
        files={"file": ("audio.txt", b"not audio", "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported format" in response.json()["detail"]


def test_analyze_calls_model_with_correct_kwargs(client, mock_model, mock_vad):
    mock_model.generate.return_value = [
        {"text": "<|en|><|NEUTRAL|><|Speech|><|withitn|>Hi", "timestamp": []}
    ]
    mock_vad.generate.return_value = [{"key": "test", "value": [[0, 200]]}]

    client.post(
        "/analyze",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
    )
    call_kwargs = mock_model.generate.call_args.kwargs
    assert call_kwargs["language"] == "auto"
    assert call_kwargs["use_itn"] is True
    assert call_kwargs["merge_vad"] is False
    assert call_kwargs["input"].endswith(".wav")


def test_analyze_returns_500_on_inference_error(client, mock_model, mock_vad):
    mock_vad.generate.return_value = [{"key": "test", "value": [[0, 1000]]}]
    mock_model.generate.side_effect = RuntimeError("GPU out of memory")

    response = client.post(
        "/analyze",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "Inference failed"


def test_analyze_returns_503_when_model_not_ready(client, mock_model, mock_vad, monkeypatch):
    monkeypatch.setattr(main_module, "model", None)
    response = client.post(
        "/analyze",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Model not ready"
