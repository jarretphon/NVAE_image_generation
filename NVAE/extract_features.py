"""Extract Inception-v3 (torch-fidelity, FID weights) pool features for real and generated images.

Usage: python extract_features.py ROOT OUTDIR [--gen-runs all|t0.7]
Saves one .npz per image set with feats (N x 2048), paths.
"""
import sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
WEIGHTS = sys.argv[3]
GEN_TEMPS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["t0.6", "t0.7", "t0.8", "t1.0"]
torch.set_num_threads(2)
fe = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"], feature_extractor_weights_path=WEIGHTS).eval()


def run(paths, name, bs=50):
    dst = OUT / f"{name}.npz"
    if dst.exists():
        return
    t0 = time.time(); feats = []
    for i in range(0, len(paths), bs):
        x = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths[i:i + bs]])
        with torch.no_grad():
            f = fe(torch.from_numpy(x).permute(0, 3, 1, 2).contiguous())[0]
        feats.append(f.numpy().astype(np.float32))
    np.savez(dst, feats=np.concatenate(feats), paths=np.array([str(p.relative_to(ROOT)) for p in paths]))
    print(f"{name}: {len(paths)} imgs in {time.time() - t0:.0f}s", flush=True)


# Real images, in torchvision ImageFolder order (sorted classes, sorted filenames) so seed-42 split indices apply.
data = ROOT / "sysu-shape-dataset-processed"
for pad, res in [("edge", 64), ("constant", 64), ("reflect", 64), ("constant", 32)]:
    d = data / pad / f"{res}x{res}"
    paths = [p for c in sorted(x.name for x in d.iterdir() if x.is_dir())
             for p in sorted((d / c).iterdir(), key=lambda q: q.name) if p.suffix.lower() == ".png"]
    run(paths, f"real_{pad}_{res}")

runs = ROOT / "evaluation/results/runs"
for t in GEN_TEMPS:
    for r in ["large_edge_aug", "large_edge", "edge", "large", "main", "large_reflect", "reflect", "32"]:
        d = runs / r / t / "images"
        if d.exists():
            run(sorted(d.glob("*.png")), f"gen_{r}_{t}")
