#!/usr/bin/env bash
# añadimos sam al entorno existente sin cambiar las versiones de pytorch
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source .venv/bin/activate
command -v uv >/dev/null
sam_revision="2b90b9f5ceec907a1c18123530e92e794ad901a4"
uv pip install --python .venv/bin/python 'hydra-core==1.3.2' 'iopath==0.1.10' 'setuptools>=61'
# las máscaras se filtran con opencv y no necesitan la extensión cuda de sam
SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python --no-deps --no-build-isolation \
  "git+https://github.com/facebookresearch/sam2.git@${sam_revision}"
python -c 'from sam2.sam2_image_predictor import SAM2ImagePredictor; print("SAM 2 preparado")'
