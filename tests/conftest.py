import sys
import types
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Stub out funasr and its transitive dependencies before any test imports
# funasr's own __init__ triggers `import torchaudio` which is not installed.
# Injecting fake modules into sys.modules prevents that import chain entirely.
# ---------------------------------------------------------------------------
_funasr_stub = types.ModuleType("funasr")
_funasr_stub.AutoModel = MagicMock  # will be overridden per-fixture below
sys.modules.setdefault("funasr", _funasr_stub)


@pytest.fixture
def mock_model():
    return MagicMock()


@pytest.fixture
def mock_vad():
    m = MagicMock()
    m.generate.return_value = [{"key": "test", "value": [[0, 1000]]}]
    return m


@pytest.fixture
def client(mock_model, mock_vad):
    """TestClient with both FunASR models mocked.

    lifespan calls AutoModel twice: first for SenseVoice, second for fsmn-vad.
    side_effect as a list makes the first call return mock_model and the second mock_vad.
    """
    with patch("funasr.AutoModel", side_effect=[mock_model, mock_vad]):
        from main import app
        with TestClient(app) as c:
            yield c
