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
def client(mock_model):
    """TestClient with FunASR model mocked — lifespan runs but skips real model download."""
    # The stub module is already in sys.modules; just replace AutoModel on it.
    with patch("funasr.AutoModel", return_value=mock_model):
        from main import app
        with TestClient(app) as c:
            yield c
