#!/bin/bash
#SBATCH --job-name=nvae-smoke64
#SBATCH --partition=interactive,gpu-a6000,gpu-a40,gpu-v100,gpu-a100-40,gpu-a100-80
#SBATCH --gres=gpu:1
#SBATCH --account=mlia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Smoke test: 3 epochs at 64x64 to check the setup and measure time per epoch.
#
# Run from the repository root:   sbatch training/smoke64.slurm
# Resume from the last checkpoint: EXTRA=--cont_training sbatch training/smoke64.slurm
#
# Partitions are limited to GPUs supported by the CUDA 12.6 PyTorch build
# (RTX 2080 Ti / 3090, V100, A40, A6000, A100).

EPOCHS=3
RES=64
NAME=smoke64

module purge
module load miniforge
PY=$HOME/.conda/envs/nvae/bin/python
REPO=$SLURM_SUBMIT_DIR
export MASTER_PORT=6020

nvidia-smi
# Log GPU memory and utilization every 60 s while training.
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu --format=csv -l 60 > $REPO/gpu_usage_${SLURM_JOB_ID}.csv &
GPUMON=$!

cd $REPO/NVAE
$PY train.py --dataset sysu_$RES \
  --data $REPO/sysu-shape-dataset-processed/constant/${RES}x${RES} \
  --root $HOME/nvae_runs --save $NAME --seed 42 \
  --epochs $EPOCHS --batch_size 32 \
  --num_latent_scales 2 --num_groups_per_scale 5 --num_latent_per_group 20 \
  --num_channels_enc 32 --num_channels_dec 32 \
  --num_preprocess_blocks 1 --num_postprocess_blocks 1 \
  --num_preprocess_cells 2 --num_postprocess_cells 2 \
  --num_cell_per_cond_enc 1 --num_cell_per_cond_dec 1 \
  --num_nf 0 --use_se --res_dist --fast_adamax \
  --learning_rate 1e-2 --warmup_epochs 1 --weight_decay_norm 1e-2 \
  --num_process_per_node 1 $EXTRA

kill $GPUMON
echo "Peak GPU memory used (MiB):"
tail -n +2 $REPO/gpu_usage_${SLURM_JOB_ID}.csv | awk -F', ' '{print $3}' | sort -n | tail -1
