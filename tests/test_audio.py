import io
import os

import numpy as np
import pytest
import soundfile as sf

from main import preprocess_audio


def _make_wav_bytes(sample_rate: int = 44100, channels: int = 2, duration: float = 0.5) -> bytes:
    """Return raw bytes of a WAV file for testing."""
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
