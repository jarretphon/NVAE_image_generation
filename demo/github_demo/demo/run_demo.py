"""One-command NVAE inference/testing demo for the oral exam.

Lives in demo/ inside the repository; run it from anywhere:

    python demo/run_demo.py --checkpoint checkpoints/sysu64_large_edge_aug_best.pt

Paths such as --checkpoint are relative to the repository root.

Steps:
  1. Load the checkpoint, re-estimate batch norm, draw --count new samples at --temperature.
  2. Label every sample with the fine-tuned ResNet-18 SYSU classifier and print the category histogram.
  3. Compute FID / KID / IS against the matching 155-image held-out test set (same code as the report).
  4. Find each sample's nearest training image (Inception features) as a memorization check.
  5. Save demo_summary.png (samples, histogram, nearest neighbours) and summary.json in the output folder.
"""
import argparse, json, os, sys, time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent  # repository root: NVAE/, evaluation/, checkpoints/, sysu-shape-dataset-processed/
# Classifier and cached features: demo/demo_assets/ if present, else directly in demo/ (GitHub web uploads flatten folders).
ASSETS = DEMO / "demo_assets" if (DEMO / "demo_assets" / "resnet18_sysu.pt").exists() else DEMO
CHECKPOINT_URL = "https://github.com/jarretphon/NVAE_image_generation/releases/download/checkpoints/{name}"
sys.path.insert(0, str(ROOT / "evaluation"))
CLASSES = ["airplane", "bicycle", "boat", "car", "motorbike"]
REAL_TRAIN_SHARE = [0.306, 0.145, 0.127, 0.196, 0.225]  # seed-42 train split


def ensure_checkpoint(path):
    """Download a missing *_best.pt from the repository's 'checkpoints' GitHub release."""
    if path.exists():
        return
    import urllib.request
    url = CHECKPOINT_URL.format(name=path.name)
    print(f"Checkpoint {path} not found; downloading {url} ...", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        sys.exit(f"\nCould not get the checkpoint ({e}).\nCopy {path.name} from the team's shared folder "
                 f"(NVAE_member3_handoff.zip) into {path.parent}, then run again.")


def ensure_references(ref):
    """Rebuild the held-out reference images from sysu-shape-dataset-processed/ if they are missing."""
    if (ref / "manifest.json").exists():
        return
    import subprocess
    print("Test reference images not found; exporting them from sysu-shape-dataset-processed/ (one time) ...", flush=True)
    subprocess.run([sys.executable, str(ROOT / "evaluation/references.py"), "--output",
                    str(ROOT / "evaluation/results/references")], check=True, cwd=ROOT)


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70, flush=True)


def load_images(paths):
    from PIL import Image
    return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])


def classify(paths, device):
    import torchvision
    from torchvision.transforms import v2
    rep = json.loads((ASSETS / "resnet18_report.json").read_text())
    m = torchvision.models.resnet18(num_classes=len(CLASSES))
    m.load_state_dict(torch.load(ASSETS / "resnet18_sysu.pt", map_location="cpu", weights_only=True))
    m.eval().to(device)
    tf = v2.Compose([v2.Resize(128, antialias=True), v2.ToDtype(torch.float32, scale=True),
                     v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    x = torch.from_numpy(load_images(paths)).permute(0, 3, 1, 2)
    probs = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            probs.append(torch.softmax(m(tf(x[i:i + 64]).to(device)), 1).cpu())
    return torch.cat(probs).numpy(), rep["confidence_threshold"]


def nearest_train(paths, padding, res, weights):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    fe = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"], feature_extractor_weights_path=str(weights) if weights else None).eval()
    x = torch.from_numpy(load_images(paths)).permute(0, 3, 1, 2).contiguous()
    with torch.no_grad():
        g = torch.cat([fe(x[i:i + 50])[0] for i in range(0, len(x), 50)]).numpy()
    z = np.load(ASSETS / f"train_feats_{padding}_{res}.npz")
    tr, tr_paths = z["feats"], [ROOT / "sysu-shape-dataset-processed" / p for p in z["paths"]]
    d = 1 - (g / np.linalg.norm(g, axis=1, keepdims=True)) @ (tr / np.linalg.norm(tr, axis=1, keepdims=True)).T
    j = d.argmin(1)
    return d[np.arange(len(j)), j], [tr_paths[k] for k in j], float(z["test_nn_median"]), float(z["test_nn_p5"])


def figure(out, paths, pred, amb, dist, nn_paths, nn_p5, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from PIL import Image
    fig = plt.figure(figsize=(13, 5.2))
    gs = fig.add_gridspec(4, 14, wspace=0.15, hspace=0.35)
    for k in range(min(24, len(paths))):  # 4 x 6 sample grid with predicted labels
        a = fig.add_subplot(gs[k // 6, k % 6]); a.imshow(Image.open(paths[k])); a.axis("off")
        a.set_title("?" if amb[k] else CLASSES[pred[k]], fontsize=7, pad=1, color="gray" if amb[k] else "black")
    a = fig.add_subplot(gs[:, 7:10])
    counts = np.bincount(pred[~amb], minlength=5) / len(pred)
    xs = np.arange(6)
    a.bar(xs - 0.2, list(REAL_TRAIN_SHARE) + [0], 0.4, color="#BBBBBB", label="real (train)")
    a.bar(xs + 0.2, list(counts) + [amb.mean()], 0.4, color="#4C72B0", label="generated")
    a.set_xticks(xs, CLASSES + ["ambig."], rotation=40, fontsize=8); a.set_ylabel("share of images")
    a.legend(fontsize=7, frameon=False); a.set_title("Predicted categories", fontsize=9)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
    order = np.argsort(dist)[:4]  # four samples closest to the training set
    for r, i in enumerate(order):
        for c, p in enumerate([paths[i], nn_paths[i]]):
            b = fig.add_subplot(gs[r, 11 + c]); b.imshow(Image.open(p)); b.axis("off")
            if c == 1: b.set_title(f"d={dist[i]:.3f}", fontsize=7, pad=1)
            if r == 0: b.text(0.5, 1.35, ["generated", "nearest train"][c], transform=b.transAxes, ha="center", fontsize=8)
    fig.text(0.86, 0.02, f"closest samples; real test p5 = {nn_p5:.3f}", ha="center", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/sysu64_large_edge_aug_best.pt")
    p.add_argument("--count", type=int, default=200, help="samples to draw (report used 1000)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--bn-iters", type=int, default=100, help="BN re-estimation batches (report used 500)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--out", type=Path, help="new output folder (default demo_runs/<timestamp>)")
    p.add_argument("--skip-metrics", action="store_true", help="skip FID/KID/IS (saves ~1-2 min on CPU)")
    a = p.parse_args()
    if not a.checkpoint.is_absolute():
        a.checkpoint = ROOT / a.checkpoint
    import sample, metrics
    t_start = time.time()
    out = a.out or ROOT / "demo_runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    weights = ROOT / "evaluation/results/assets/inception-v3.pth"
    if not weights.exists():
        print("Note: offline Inception weights not found; torch-fidelity will download the official copy (needs internet).")
        weights = None
    ensure_checkpoint(a.checkpoint)

    banner(f"1/4  Sampling {a.count} images from {a.checkpoint.name} at T={a.temperature}")
    t = time.time()
    sample.generate(Namespace(checkpoint=a.checkpoint, out=out, temperature=a.temperature, count=a.count, seed=a.seed,
                              device=a.device, batch_size=16, bn_iters=a.bn_iters, bn_batch_size=16))
    man = json.loads((out / "manifest.json").read_text())
    padding, res = man["padding"], man["resolution"]
    paths = sorted((out / "images").glob("*.png"))
    print(f"   done in {time.time()-t:.0f}s  ({padding} padding, {res}x{res})")

    banner("2/4  Category labels (fine-tuned ResNet-18, trained on real SYSU images)")
    dev = sample.choose_device(a.device)
    probs, tau = classify(paths, dev if dev.type != "mps" else torch.device("cpu"))
    pred, conf = probs.argmax(1), probs.max(1); amb = conf < tau
    print(f"   {'category':<11}{'generated':>10}{'real train':>12}")
    for i, c in enumerate(CLASSES):
        print(f"   {c:<11}{(pred[~amb] == i).mean() * (1 - amb.mean()):>10.1%}{REAL_TRAIN_SHARE[i]:>12.1%}")
    print(f"   {'ambiguous':<11}{amb.mean():>10.1%}{'':>12}   (confidence < {tau:.2f})")

    scores = None
    if not a.skip_metrics:
        banner("3/4  FID / KID / IS vs the 155-image held-out test set")
        ref = ROOT / f"evaluation/results/references/{padding}/{res}x{res}/test"
        ensure_references(ref)
        mout = out / "metrics.json"
        metrics.score(Namespace(samples=out, reference=ref, output=mout, expected_count=a.count, device="cuda" if dev.type == "cuda" else "cpu",
                                batch_size=32, threads=min(os.cpu_count() or 1, 4), seed=42, kid_subset_size=min(100, a.count),
                                kid_subsets=100, weights=weights, cache_dir=ASSETS / "fidelity_cache"))
        s = json.loads(mout.read_text())["metrics"]
        scores = {"FID": s["frechet_inception_distance"], "KIDx1000": 1000 * s["kernel_inception_distance_mean"],
                  "KIDx1000_std": 1000 * s["kernel_inception_distance_std"], "IS": s["inception_score_mean"], "IS_std": s["inception_score_std"]}
        print(f"   FID {scores['FID']:.1f}   KIDx1000 {scores['KIDx1000']:.1f} ± {scores['KIDx1000_std']:.1f}   IS {scores['IS']:.2f} ± {scores['IS_std']:.2f}")
        if a.count < 1000:
            print(f"   note: FID is biased upward with {a.count} samples; report values use 1,000 samples.")
    else:
        banner("3/4  Metrics skipped (--skip-metrics)")

    banner("4/4  Memorization check: nearest training image for every sample")
    dist, nn_paths, base_med, base_p5 = nearest_train(paths, padding, res, weights)
    print(f"   median distance to nearest train image: generated {np.median(dist):.3f} vs real test images {base_med:.3f}")
    print(f"   samples closer than the closest 5% of real test images ({base_p5:.3f}): {(dist < base_p5).sum()} of {len(dist)}")

    title = (f"{a.checkpoint.name}  T={a.temperature}  n={a.count}" +
             (f"  |  FID {scores['FID']:.1f}  KIDx1000 {scores['KIDx1000']:.1f}  IS {scores['IS']:.2f}" if scores else ""))
    figure(out / "demo_summary.png", paths, pred, amb, dist, nn_paths, base_p5, title)
    json.dump({"manifest": man, "metrics": scores, "ambiguous_share": float(amb.mean()), "confidence_threshold": tau,
               "category_share": {c: float(((pred == i) & ~amb).mean()) for i, c in enumerate(CLASSES)},
               "nn_median": float(np.median(dist)), "test_nn_median": base_med, "n_below_test_p5": int((dist < base_p5).sum())},
              open(out / "summary.json", "w"), indent=2)
    with open(out / "labels.csv", "w") as f:
        f.write("filename,predicted,confidence,ambiguous,nn_train_image,nn_distance\n")
        for q, k, c, am, n, d in zip(paths, pred, conf, amb, nn_paths, dist):
            f.write(f"{q.name},{CLASSES[k]},{c:.4f},{am},{n.parent.name}/{n.name},{d:.4f}\n")
    banner(f"Done in {time.time()-t_start:.0f}s. Open {out / 'demo_summary.png'}")
    if sys.platform == "win32":
        os.startfile(out / "demo_summary.png")


if __name__ == "__main__":
    main()
