#!/bin/bash
#SBATCH --job-name=nvae-sample-run
#SBATCH --partition=interactive,gpu-a6000,gpu-a40,gpu-v100,gpu-a100-40,gpu-a100-80
#SBATCH --gres=gpu:1
#SBATCH --account=mlia
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Sample grids from the best checkpoint of one run, with batch-norm statistics
# re-estimated at each temperature (T = 0.5, 0.6, 0.7, 0.8, 1.0).
#
# Run from the repository root:   RUN=sysu64_main sbatch training/sample_run.slurm
# Output: samples_bn_$RUN/ in the repository root.

: "${RUN:?set RUN, e.g. RUN=sysu64_main sbatch training/sample_run.slurm}"
module purge
module load miniforge
PY=$HOME/.conda/envs/nvae/bin/python
REPO=$SLURM_SUBMIT_DIR
nvidia-smi --query-gpu=name --format=csv
cd $REPO/NVAE
MASTER_PORT=$((6040 + SLURM_JOB_ID % 100)) $PY $REPO/training/sample_grid.py \
  --checkpoint $HOME/nvae_runs/eval-$RUN/checkpoint_best.pt --out $REPO/samples_bn_$RUN
