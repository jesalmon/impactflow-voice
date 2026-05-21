import main as main_module

import numpy as np
import pytest


def _pcm(seconds: float = 2.0) -> bytes:
    return np.zeros(int(16_000 * seconds), dtype=np.int16).tobytes()


def test_ws_streams_single_segment(client, mock_model, mock_vad):
    mock_vad.generate.return_value = [{"key": "test", "value": [[0, 2000]]}]
    mock_model.generate.return_value = [
        {"text": "<|en|><|NEUTRAL|><|Speech|><|withitn|>Hello world"}
    ]

    with client.websocket_connect("/ws/analyze") as ws:
        ws.send_bytes(_pcm(2.0))
        ws.send_text("end")
        seg = ws.receive_json()

    assert seg["text"] == "Hello world"
    assert seg["emotion"] == "neutral"
    assert seg["start"] == 0.0
    assert seg["end"] == 2.0
    assert seg["speaker"] == "Speaker_1"


def test_ws_streams_multiple_segments(client, mock_model, mock_vad):
    mock_vad.generate.return_value = [
        {"key": "test", "value": [[0, 1000], [1500, 3000]]}
    ]
    mock_model.generate.side_effect = [
        [{"text": "<|en|><|HAPPY|><|Speech|><|withitn|>First"}],
        [{"text": "<|en|><|ANGRY|><|Speech|><|withitn|>Second"}],
    ]

    with client.websocket_connect("/ws/analyze") as ws:
        ws.send_bytes(_pcm(3.0))
        ws.send_text("end")
        seg1 = ws.receive_json()
        seg2 = ws.receive_json()

    assert seg1["emotion"] == "happy"
    assert seg1["text"] == "First"
    assert seg1["start"] == 0.0
    assert seg1["end"] == 1.0
    assert seg2["emotion"] == "angry"
    assert seg2["text"] == "Second"
    assert seg2["start"] == 1.5
    assert seg2["end"] == 3.0


def test_ws_empty_audio_no_segments(client, mock_model, mock_vad):
    mock_vad.generate.return_value = [{"key": "test", "value": []}]

    with client.websocket_connect("/ws/analyze") as ws:
        ws.send_bytes(_pcm(0.5))
        ws.send_text("end")
        # No segments emitted — connection closes cleanly


def test_ws_closes_when_model_not_ready(client, monkeypatch):
    monkeypatch.setattr(main_module, "model", None)

    with client.websocket_connect("/ws/analyze") as ws:
        with pytest.raises(Exception):
            ws.receive_json()
