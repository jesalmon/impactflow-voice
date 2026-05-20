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
