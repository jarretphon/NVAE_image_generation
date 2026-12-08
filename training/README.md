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

### Padding comparison

The square images are padded three ways (`sysu-shape-dataset-processed/{constant,edge,reflect}`).
Each comparison changes only the padding; model, settings and train/validation/test split
(seed 42) are identical. It is run at two model sizes:

| Padding | 2 latent scales x 5 groups (4.25 M) | 3 latent scales x 4 groups (13.5 M) |
|---|---|---|
| constant (black) | `train64.slurm` | `train64_large.slurm` |
| edge | `train64_edge.slurm` | `train64_large_edge.slurm` |
| reflect | `train64_reflect.slurm` | `train64_large_reflect.slurm` |

```bash
sbatch training/train64_edge.slurm
sbatch training/train64_reflect.slurm
sbatch training/train64_large.slurm
sbatch training/train64_large_edge.slurm
sbatch training/train64_large_reflect.slurm
```

### Augmentation run

`train64_large_edge_aug.slurm` is `train64_large_edge.slurm` plus mild random crops
(`--random_crop 0.85`: a square crop covering 88 to 100% of the image area, at a random
position, resized back to 64x64; training images only). The option is off by default.

```bash
sbatch training/train64_large_edge_aug.slurm
```

Bits/dim is not comparable across padding styles (black padding is almost free to predict),
so the padding runs are compared mainly by their samples.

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

All runs: 1,000 epochs, batch 32, one GPU. `checkpoint_best.pt` is the epoch with the lowest
validation NELBO. Bits/dim is only comparable within the same padding and resolution.

| Run (save name) | Resolution | Scales x groups | Params | Padding | Best epoch | Best bits/dim | Epoch 999: ELBO / 1,000-sample log p |
|---|---|---|---|---|---|---|---|
| `sysu64_main` | 64x64 | 2 x 5 | 4.25 M | constant | 980 | 2.462 | 2.462 / 2.434 |
| `sysu64_edge` | 64x64 | 2 x 5 | 4.25 M | edge | 999 | 2.695 | 2.695 / 2.647 |
| `sysu64_reflect` | 64x64 | 2 x 5 | 4.25 M | reflect | 980 | 3.452 | 3.453 / 3.424 |
| `sysu64_large` | 64x64 | 3 x 4 | 13.5 M | constant | 280 | 2.628 | 3.003 / 2.934 |
| `sysu64_large_edge` | 64x64 | 3 x 4 | 13.5 M | edge | 680 | 2.878 | 2.920 / 2.869 |
| `sysu64_large_reflect` | 64x64 | 3 x 4 | 13.5 M | reflect | 400 | 3.673 | 4.143 / 4.087 |
| `sysu64_large_edge_aug` | 64x64 | 3 x 4 | 13.5 M | edge + random crops | 999 | 2.752 | 2.752 / 2.719 |
| `sysu32` | 32x32 | 2 x 5 | 4.25 M | constant | 380 | 2.973 | 3.166 / 3.067 |

The 32x32 model and the three large models without crops overfit (validation loss rises after
the best epoch while training loss keeps falling); always sample from `checkpoint_best.pt`.

## Sampling

Sample grids from a run's best checkpoint, with batch-norm statistics re-estimated at
each temperature (as in the NVAE paper; without this, samples are much worse):

```bash
RUN=sysu64_main sbatch training/sample_run.slurm   # writes samples_bn_sysu64_main/
```

`RUN` is the run's save name (`sysu64_main`, `sysu64_large_edge_aug`, ...). Each
temperature gives `t<T>_mean.png` (decoder mean) and `t<T>_sample.png` (random draw).

## Utilities

```bash
python training/plot_curves.py ~/nvae_runs/eval-sysu64_main/log.txt --res 64 --out curves_sysu64.png
python training/extract_samples.py ~/nvae_runs/eval-sysu64_main --out samples_sysu64 --at_epoch 980
```
`plot_curves.py` plots training NELBO and validation bits/dim; `extract_samples.py` saves the
sample grids logged during training.
