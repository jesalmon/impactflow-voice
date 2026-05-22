# ── Base: PyTorch with CUDA (matches ci-gpu) ──────────────────────────────────
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

WORKDIR /app

# System deps for librosa / soundfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 ffmpeg build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps (torch/torchaudio already in base image — skip to avoid
# re-downloading; requirements.txt pins >=, so this is safe)
COPY requirements.txt .
RUN pip install --no-cache-dir \
    fastapi "uvicorn[standard]" python-multipart \
    funasr librosa soundfile numpy \
    && rm -rf /root/.cache/pip

# Pre-download model weights at build time so container startup is fast.
# Models land in /root/.cache/modelscope (FunASR default).
RUN python - <<'EOF'
from funasr import AutoModel
AutoModel(model="iic/SenseVoiceSmall", trust_remote_code=True)
AutoModel(model="fsmn-vad", trust_remote_code=True)
EOF

COPY main.py .
COPY test_stream.html .

EXPOSE 8001

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
