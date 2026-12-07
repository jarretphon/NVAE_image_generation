# Training NVAE on SYSU-Shape (Rivanna)

Unconditional NVAE ([Vahdat & Kautz, 2020](https://arxiv.org/abs/2007.03898)) trained on the
SYSU-Shape dataset (airplane, bicycle, boat, car, motorbike), using the official NVIDIA
implementation in `NVAE/` with a SYSU-Shape data loader and compatibility updates for
PyTorch 2.x / NumPy 2.x.

## Setup (once, on a Rivanna login node)

```bash
bash training/setup_env.sh
```
Creates the conda environment `nvae` (Python 3.11, PyTorch 2.x built for CUDA 12.6).

## Training

Run from the repository root:

```bash
sbatch training/smoke64.slurm   # optional: 3-epoch check of the setup
sbatch training/train64.slurm   # main model, 64x64
sbatch training/train32.slurm   # comparison model, 32x32
```

Resume an interrupted run from its last checkpoint:

```bash
EXTRA=--cont_training sbatch training/train64.slurm
```

Outputs go to `~/nvae_runs/eval-<name>/`: `log.txt`, TensorBoard event files,
`checkpoint.pt` (latest) and `checkpoint_best.pt` (lowest validation NELBO).

## Configuration

| Setting | Value |
|---|---|
| Data | `sysu-shape-dataset-processed/constant/{64x64,32x32}`, 80/10/10 split (seed 42), random horizontal flips for training |
| Latent hierarchy | 2 scales x 5 groups, 20 latent channels per group |
| Channels (encoder / decoder) | 32 / 32 |
| Cells per group | 1 (encoder and decoder) |
| Normalizing flows | none |
| Batch size | 32, one GPU |
| Optimizer | Adamax, lr 1e-2, 5 warm-up epochs, cosine decay |
| KL warm-up | first 30% of training |
| Spectral regularization | 1e-2 |
| Epochs | 1000 |
| Parameters | 4.25 M |

## Results (validation set, 154 images)

| Run | GPU | Time | Best validation bits/dim (epoch) | Final validation bits/dim, ELBO / 1,000-sample log p |
|---|---|---|---|---|
| 64x64 | RTX 2080 Ti | 3 h 17 min | 2.462 (980) | 2.462 / 2.434 |
| 32x32 | RTX 3090 | ~3 h 30 min | 2.973 (380) | 3.166 / 3.067 |

The 32x32 model overfits after epoch 380 (validation loss rises while training loss keeps
falling); use `checkpoint_best.pt` for both runs.

## Utilities

```bash
python training/plot_curves.py ~/nvae_runs/eval-sysu64_main/log.txt --res 64 --out curves_sysu64.png
python training/extract_samples.py ~/nvae_runs/eval-sysu64_main --out samples_sysu64 --at_epoch 980
```
`plot_curves.py` plots training NELBO and validation bits/dim; `extract_samples.py` saves the
sample grids logged during training.
