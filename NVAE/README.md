# Category analysis (Levi's tasks 1 and 2)

## Classifier (task 1)
- Features: 2048-d Inception-v3 pool features from torch-fidelity `inception-v3-compat`, the same network and weights (`evaluation/results/assets/inception-v3.pth`, SHA256 6726825d…) used for FID/KID/IS.
- Model: StandardScaler and multinomial logistic regression. C = 0.003 was chosen on the validation split.
- Data: seed-42 `split_dataset` splits, giving 1,232 train, 154 val and 155 test images per variant. Training pools edge, constant and reflect at 64px plus constant at 32px.
- Class mapping (ImageFolder order): 0 airplane, 1 bicycle, 2 boat, 3 car, 4 motorbike.
- Held-out test accuracy: edge-64 0.942, constant-64 0.948, reflect-64 0.942, constant-32 0.929. Full per-class report is in `classifier_report.txt`.
- "Ambiguous" means max softmax probability < τ = 0.656. τ is the 5th percentile of max probability among correctly classified real validation images.

## Generated samples (task 2)
- `generated_predictions.csv` has one row per image (32,000 rows) with these columns: run, temperature, filename, predicted, confidence, ambiguous, noise_score, noise_artifact and per-class probabilities.
- `category_summary.csv` has one row per run × temperature. It gives the ambiguous share, the category shares (all samples and confident-only), total-variation distance and χ² against the training distribution, and the noise-artifact share.
- `category_rows_t07.tex` holds the LaTeX rows for every run at T = 0.7.
- `coverage_section.tex` is a drop-in replacement for the report's "Category Coverage and Diversity" subsection. Copy `figures/*.png` into `report/figures/` first.
- noise_artifact marks impulse-noise speckle. It is set when the share of pixels that differ by more than 100 from their 3×3 median is higher than on any real image with the same padding.

## Caveats
- The classifier only saw real photos. On blurry samples it can label from background or context, such as white backdrops being read as bicycle. Use the audit before stating per-class precision.
- With constant padding, the height of the black bars shows the source image's aspect ratio, which differs by class. Category mixes for constant-padded runs (main, large, 32) are therefore confounded. Compare edge runs with edge runs.

## Blind human audit
The audit covers 240 images: per headline run at T = 0.7, 20 random confident samples per predicted class plus 20 ambiguous ones, shuffled.
1. Open `audit/audit_page_01.png` … `06.png`. The image numbers match `audit_id`.
2. Fill `human_label` in `audit/audit_sheet.csv` with airplane, bicycle, boat, car, motorbike or unrecognizable. Don't open `audit_key.csv` while labeling.
3. Run `python scripts/score_audit.py audit`. It writes `audit/audit_results.csv`, which gives per-label human agreement.

## Reproduce
Replace `<HANDOFF>` with the path to the unzipped `NVAE_member3_handoff` folder. From this folder, with torch, torchvision, torch-fidelity==0.4.0, scikit-learn, scipy, pandas and matplotlib installed:
```
python scripts/make_splits.py <HANDOFF> splits.json
python scripts/extract_features.py <HANDOFF> feats <HANDOFF>/evaluation/results/assets/inception-v3.pth
python scripts/category_analysis.py feats splits.json <HANDOFF> out
```
Feature extraction takes about 75 ms per image on CPU, roughly 50 minutes for all 38k images. The extracted features are included in `feats/`, so you can skip that step.
