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


def test_empty_result_returns_empty_list():
    assert parse_segments([]) == []
