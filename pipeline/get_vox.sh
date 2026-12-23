#!/bin/bash
# Everything VoxCPM2 needs on a GitHub machine. The package drags in a web app and training tools; only what it really imports is installed.
set -e
bash "$(dirname "$0")/get_ffmpeg.sh"
timeout 300 pip -q install torch==2.16.0 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cpu || timeout 300 pip -q install torch==2.16.0 torchaudio==2.11.1
pip -q install --no-deps voxcpm==2.0.3
timeout 300 pip -q install transformers==5.27.1 einops==0.8.2 pydantic==2.14.4 wetext==0.2.1 inflect soundfile==0.14.0 librosa==1.1.0 \
  huggingface_hub==2.8.0 safetensors tqdm faster-whisper==1.2.1 onnxruntime sherpa-onnx==2.0.4
