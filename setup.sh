#!/usr/bin/env bash
# One-time setup: creates .venv and downloads the two models (~700 MB total).
set -euo pipefail
cd "$(dirname "$0")"

command -v ffmpeg >/dev/null || { echo "ffmpeg not found. Install it with: brew install ffmpeg"; exit 1; }
command -v uv >/dev/null     || { echo "uv not found. Install it with: brew install uv"; exit 1; }

echo "Creating Python 3.11 environment in .venv ..."
uv venv -q -p 3.11 .venv

echo "Installing packages ..."
# VoiceFixer breaks on newer torch, so torch is pinned to 2.4.1.
VIRTUAL_ENV=.venv uv pip install -q voicefixer "torch==2.4.1" "torchaudio==2.4.1" "numpy<2" soundfile scipy
# Demucs 4.0.1 pins an old torchaudio it doesn't actually need, so install it without deps.
VIRTUAL_ENV=.venv uv pip install -q --no-deps demucs==4.0.1
VIRTUAL_ENV=.venv uv pip install -q dora-search einops julius lameenc openunmix pyyaml tqdm

echo "Downloading models (first time only) ..."
.venv/bin/python -W ignore - <<'EOF' 2>&1 | grep -vi warning || true
from demucs.pretrained import get_model
get_model("htdemucs")
from voicefixer import VoiceFixer
VoiceFixer()
EOF

echo
echo "Done. Try:  .venv/bin/python main.py your_video.mp4"
