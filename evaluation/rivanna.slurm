#!/bin/bash
#SBATCH --job-name=nvae-eval-check
#SBATCH --partition=interactive,gpu-a6000,gpu-a40,gpu-v100,gpu-a100-40,gpu-a100-80
#SBATCH --gres=gpu:1
#SBATCH --account=mlia
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Submit from the repository root. CHECKPOINT must be the large_edge_aug best
# checkpoint. PYTHON can select a separate evaluation environment.
set -euo pipefail
TEAM_ROOT="${TEAM_ROOT:-/standard/mlia/MLIA-NVAE-2026}"
CHECKPOINT="${CHECKPOINT:-$TEAM_ROOT/checkpoints/sysu64_large_edge_aug_best.pt}"
PYTHON="${PYTHON:-$TEAM_ROOT/envs/nvae-eval/bin/python}"
WEIGHTS="${WEIGHTS:-$TEAM_ROOT/assets/inception-v3.pth}"
cd "$SLURM_SUBMIT_DIR"
CHECKPOINT="$(realpath "$CHECKPOINT")"
RESULTS="${RESULTS:-$SLURM_SUBMIT_DIR/evaluation/rivanna-results/$SLURM_JOB_ID}"
mkdir -p "$RESULTS"
exec > "$RESULTS/job.log" 2>&1

"$PYTHON" - <<'PY'
import sys
import torch
import torchvision
import torch_fidelity
from importlib.metadata import version
if not torch.cuda.is_available():
    raise RuntimeError("Request a GPU allocation before running the test")
print("Python", sys.version)
for name in ["torch", "torchvision", "torch-fidelity", "numpy", "scipy", "scikit-learn"]:
    print(name, version(name))
print("GPU", torch.cuda.get_device_name(0))
PY
sha256sum evaluation/sample.py evaluation/metrics.py NVAE/model.py NVAE/distributions.py > "$RESULTS/source_files.sha256"
"$PYTHON" -m pip freeze > "$RESULTS/environment.txt"
nvidia-smi

"$PYTHON" evaluation/references.py --output "$RESULTS/references"
"$PYTHON" evaluation/sample.py --checkpoint "$CHECKPOINT" \
    --out "$RESULTS/run" --temperature 0.7 --count 1000 --seed 42 \
    --device cuda --batch-size 16 --bn-iters 500 --bn-batch-size 16

# The setup script downloads and verifies these weights on the login node.
"$PYTHON" evaluation/metrics.py \
    --samples "$RESULTS/run" \
    --reference "$RESULTS/references/edge/64x64/test" \
    --output "$RESULTS/run/metrics.json" --expected-count 1000 \
    --device cuda --batch-size 32 --threads 4 --seed 42 \
    --kid-subsets 100 --kid-subset-size 100 --weights "$WEIGHTS"
# Temporary-file modes can mask the team's inherited named-user access.
chmod -R g+rX "$RESULTS"
TEAM_OWNER="$(stat -c '%U' "$TEAM_ROOT")"
setfacl -Rn -m "u:$TEAM_OWNER:rX" "$RESULTS"
echo "Completed CUDA sampling and FID/KID/IS. Results saved in $RESULTS"
