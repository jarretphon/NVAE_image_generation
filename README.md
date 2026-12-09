For the verified Rivanna sampling and metric pipeline, shared environment and checkpoints, see [evaluation instructions](evaluation/README.md#rivanna-quick-start).

# Live demo (oral exam)

One command that loads a trained NVAE checkpoint, draws new samples, labels them with a
ResNet-18 SYSU-Shape classifier, computes FID / KID / IS against the 155 held-out test
images, and finds each sample's nearest training image (memorization check).

## What the demo needs (not all of it is in Git)
The large data files are Git-ignored in this repository. Put them at the repository root:

| Path | Where to get it |
|---|---|
| `checkpoints/*_best.pt` | team shared folder / `NVAE_member3_handoff.zip` |
| `evaluation/results/references/` | handoff zip, or `python evaluation/references.py --output evaluation/results/references` |
| `evaluation/results/assets/inception-v3.pth` | handoff zip (offline metric weights) |
| `sysu-shape-dataset-processed/` | handoff zip, or the preprocessing notebook |

`demo/demo_assets/` *is* committed: the fine-tuned ResNet-18 (fp16, 22 MB) and cached
Inception features of the training images, so no classifier training or feature extraction is needed.

## Run
Windows: double-click `demo\run_demo.bat` (first run sets up `.venv-eval`, ~5 min; needs Python 3.10–3.12).

Any OS, in an environment with `evaluation/requirements.txt` + `matplotlib`:
```
python demo/run_demo.py --checkpoint checkpoints/sysu64_large_edge_aug_best.pt
```
Output goes to `demo_runs/<timestamp>/`: `demo_summary.png`, `summary.json`, `labels.csv`, `metrics.json`, `images/`.

Options: `--temperature 1.0`, `--count 1000 --bn-iters 500` (report settings, slower),
`--skip-metrics` (fastest), `--device cpu|cuda|mps`.

## Expected result
Default run (large_edge_aug, T = 0.7, 200 samples, 100 BN batches, seeds 42/43) on CPU:
FID 177.5, KID×1000 71.0, IS 3.51, 0 of 200 samples closer to the training set than the
closest 5% of real test images. Report values (1,000 samples, 500 BN batches): FID 168.18,
KID×1000 77.80, IS 3.78. FID is biased upward with fewer samples; KID is the fair live comparison.
About 2.5 min on a 2-core CPU.
