# NVAE on SYSU-Shape: Live Inference and Testing Demo

This is a one-command demo of the full inference and testing pipeline for our NVAE models. It takes a trained checkpoint, generates brand-new images, and then checks them against the real data in four ways: sample quality, category coverage, distribution metrics and memorization.

![Example demo output](example_summary.png)

*Example output: `sysu64_large_edge_aug_best.pt`, T = 0.7, 200 samples.*

---

## What the demo does

| Step | What happens | Why it matters |
|---|---|---|
| **1. Generate** | Loads the checkpoint and re-estimates its batch-norm statistics on samples from the prior. Then it draws new images at latent temperature *T*. | The stored BN statistics come from *encoded real images*, but prior samples produce different activations. Without re-estimation, samples are washed-out textures. |
| **2. Label** | A ResNet-18 fine-tuned on real SYSU-Shape images (94.2% test accuracy) labels every sample as airplane, bicycle, boat, car or motorbike. Samples below 0.60 confidence are marked **?** (ambiguous). | Shows whether the model covers all five categories or favors some of them (mode collapse). Inception Score can't show this because it uses ImageNet classes. |
| **3. Score** | Computes **FID**, **KID** and **IS** against the 155 held-out test images, which the model never saw. It uses the same code and offline Inception weights as the report. | These are standard measures of sample quality and of how close the generated distribution is to the real one. |
| **4. Memorization check** | Finds each sample's nearest training image in Inception feature space. That distance is compared with how far real held-out test images are from the training set. | If samples sat closer to training images than unseen real images do, the model would be copying. It isn't. |

The run ends with **`demo_summary.png`**, a single figure with four parts:
- **Left:** 24 samples with their predicted labels.
- **Middle:** a histogram of predicted categories, generated vs. real training data.
- **Title:** the FID, KID and IS scores.
- **Right:** the four samples closest to the training set, each next to its nearest training image.

---

## Requirements

Code, already in this repository:
- `NVAE/`
- `evaluation/`
- `preprocessing/`
- `sysu-shape-dataset-processed/`
- `demo/`, including the trained classifier (`resnet18_sysu.pt`) and cached training-image features (`train_feats_*.npz`). These can sit directly in `demo/` or in `demo/demo_assets/`.

Large files that are **not in Git** are fetched or rebuilt automatically on the first run (needs internet):

| Path | How the demo gets it |
|---|---|
| `checkpoints/*_best.pt` | Downloaded from this repository's **`checkpoints`** release, or copy it in from the team's shared `NVAE_member3_handoff.zip` |
| `evaluation/results/references/` | Rebuilt from `sysu-shape-dataset-processed/` with `evaluation/references.py` |
| `evaluation/results/assets/inception-v3.pth` | If absent, torch-fidelity downloads the official Inception weights |

Python **3.10–3.12** is recommended. With these versions the pinned package versions from `evaluation/requirements.txt` are installed. Newer Python also works, but it installs current package versions instead.

---

## Running it

**Windows (one click).** Double-click `demo\run_demo.bat`.
- The first run creates a `.venv-eval` environment in the repository root and installs the packages. This takes about 5 minutes and needs internet.
- Later runs start immediately.
- The summary figure opens automatically when the run finishes.

**Any OS:**
```bash
python -m venv .venv-eval
# Windows: .venv-eval\Scripts\activate    macOS/Linux: source .venv-eval/bin/activate
pip install -r evaluation/requirements.txt matplotlib
python demo/run_demo.py --checkpoint checkpoints/sysu64_large_edge_aug_best.pt
```

A default run takes about 2.5 minutes on a 2-core CPU. A GPU (CUDA or Apple MPS) is used automatically if available.

### Options

| Flag | Default | Effect |
|---|---|---|
| `--checkpoint PATH` | `checkpoints/sysu64_large_edge_aug_best.pt` | Which model to sample |
| `--temperature T` | `0.7` | Latent temperature. Lower is cleaner but less varied; try `1.0` for comparison. |
| `--count N` | `200` | Number of samples. The report used 1,000. |
| `--bn-iters N` | `100` | BN re-estimation batches. The report used 500. |
| `--skip-metrics` | off | Skip FID/KID/IS for the fastest run |
| `--device` | `auto` | `cpu`, `cuda` or `mps` |
| `--out DIR` | `demo_runs/<timestamp>` | Output folder |

Examples:
```bash
python demo/run_demo.py --temperature 1.0                                    # quality vs. diversity trade-off
python demo/run_demo.py --checkpoint checkpoints/sysu64_large_edge_best.pt   # model without crop augmentation
python demo/run_demo.py --count 1000 --bn-iters 500                          # report settings (slower)
```

### Output

Each run writes a new folder, `demo_runs/<timestamp>/`:

| File | Contents |
|---|---|
| `demo_summary.png` | The summary figure shown above |
| `images/` | The generated PNGs |
| `labels.csv` | One row per sample: predicted category, confidence, ambiguous flag, nearest training image and distance |
| `metrics.json` | FID, KID and IS with full provenance |
| `summary.json` | Category shares, ambiguous share and memorization statistics |
| `manifest.json` | Checkpoint hash, seeds, temperature and device |

---

## Expected results

Seeds are fixed (BN seed 42, sampling seed 43), so a default run gives the same output on any CPU.

| Setting | FID ↓ | KID ×10³ ↓ | IS ↑ |
|---|---|---|---|
| Demo default (200 samples, 100 BN batches) | 177.5 | 71.0 | 3.51 |
| Report (1,000 samples, 500 BN batches) | 168.18 | 77.80 | 3.78 |

- **FID is higher in the demo** because FID is biased upward with fewer samples. KID is unbiased, so it is the fair number to compare live.
- **Category mix:** all five categories appear, but bicycles almost disappear (14.5% of the training data) and airplanes are below their 30.6% share. This is partial mode concentration, not collapse.
- **Memorization:** samples are farther from the training set than held-out test images are (median distance about 0.20 vs. 0.16). No sample falls below the test set's 5th-percentile distance.

---

## Notes and limitations

- The category labels come from a classifier trained on real photographs. Generated images are blurrier, so exact per-class shares are approximate, although the overall trends hold.
- Metrics use only 155 test images. Compare checkpoints that share the same padding and resolution, because their reference sets match.
- The report's samples were made on Apple MPS. Running `--count 1000 --bn-iters 500` on other hardware gives close, but not necessarily identical, numbers.
