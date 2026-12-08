#!/bin/bash
# One-time setup on Rivanna (run on the LOGIN node, ~10 min):   bash setup_env.sh
# Creates the conda env "nvae" with PyTorch built for CUDA 12.6 (works on V100, A100, A40, A6000).
# Uses the env's own pip/python by full path instead of `source activate`, which does not work
# reliably in non-interactive scripts on Rivanna (packages could land in the wrong Python).
set -e
module load miniforge
conda create -y -n nvae python=3.11
PIP=$HOME/.conda/envs/nvae/bin/pip
PY=$HOME/.conda/envs/nvae/bin/python
$PIP install torch torchvision --index-url https://download.pytorch.org/whl/cu126
$PIP install tensorboardX tensorboard lmdb scipy scikit-learn matplotlib pillow
$PY -c "import torch, torchvision, numpy; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| numpy', numpy.__version__)"
echo "Environment nvae is ready."
