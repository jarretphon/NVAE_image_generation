"""Score a generated PNG folder, or a validation split, against its matched test split."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import tempfile

from PIL import Image
import torch
import torch_fidelity


def inspect_images(path):
    if not path.is_dir():
        raise ValueError(f"Missing input directory: {path}")
    manifest_path = path / "manifest.json"
    if path.name == "images" and not manifest_path.exists():
        manifest_path = path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if (path / "images").is_dir() and "checkpoint" in manifest:
        path = path / "images"
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not files:
        raise ValueError(f"No PNG images in {path}")
    if len(files) != manifest.get("count", len(files)):
        raise ValueError(f"Image count does not match manifest in {path}")
    documented = manifest.get("files")
    if documented is not None and set(documented) != {p.name for p in files}:
        raise ValueError(f"PNG filenames do not match manifest in {path}")
    digest = hashlib.sha256()
    resolution = manifest.get("resolution")
    for p in files:
        with Image.open(p) as im:
            resolution = resolution or im.width
            if im.format != "PNG" or im.mode != "RGB" or im.size != (resolution, resolution):
                raise ValueError(f"Expected {resolution}x{resolution} RGB PNG: {p}")
            im.verify()
        h = hashlib.sha256(p.read_bytes()).digest()
        if documented is not None and h.hex() != documented[p.name]["sha256"]:
            raise ValueError(f"Reference image differs from export: {p}")
        digest.update(p.name.encode() + b"\0" + h)
    info = {k: v for k, v in manifest.items() if k != "files"}
    info.update(path=str(path), count=len(files), resolution=resolution, sha256=digest.hexdigest())
    return info, documented


def score(args):
    samples, sample_docs = inspect_images(args.samples)
    reference, ref_docs = inspect_images(args.reference)
    if not ref_docs or reference.get("split") != "test" or reference.get("split_seed") != 42 or reference["count"] != 155:
        raise ValueError("Use the 155-image test directory exported by references.py")
    if samples["resolution"] != reference["resolution"] or samples.get("padding", reference["padding"]) != reference["padding"]:
        raise ValueError("Sample and reference preprocessing differ")
    if args.expected_count is not None and samples["count"] != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} samples, found {samples['count']}")
    if sample_docs:
        overlap = set(d["source"] for d in sample_docs.values()) & set(d["source"] for d in ref_docs.values())
        if samples.get("split") != "val" or overlap:
            raise ValueError("Real/real checks require disjoint validation and test splits")
    if not 2 <= args.kid_subset_size <= min(samples["count"], reference["count"]):
        raise ValueError("KID subset size must fit both sets and be at least 2")
    if samples["count"] < 10:
        raise ValueError("At least 10 samples are needed for the 10 Inception Score splits")
    if min(args.kid_subsets, args.batch_size, args.threads) < 1:
        raise ValueError("KID subset count, batch size, and thread count must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    settings = dict(device=args.device, seed=args.seed, isc_splits=10, kid_subset_size=args.kid_subset_size,
                    kid_subsets=args.kid_subsets, batch_size=args.batch_size, threads=args.threads,
                    feature_extractor="inception-v3-compat", torch_fidelity=version("torch-fidelity"),
                    torch=str(torch.__version__), numpy=version("numpy"))
    if args.weights:
        settings["weights_sha256"] = hashlib.sha256(args.weights.read_bytes()).hexdigest()
        if not settings["weights_sha256"].startswith("6726825d"):
            raise ValueError("Expected official torch-fidelity Inception weights (SHA256 prefix 6726825d)")
    torch.set_num_threads(args.threads)
    # Reuse expensive reference features only if the image bytes and computation match.
    cache_key = hashlib.sha256(json.dumps([reference["sha256"], settings], sort_keys=True).encode()).hexdigest()
    scores = torch_fidelity.calculate_metrics(
        input1=samples["path"], input2=reference["path"], cuda=args.device == "cuda",
        feature_extractor=settings["feature_extractor"],
        feature_extractor_weights_path=str(args.weights) if args.weights else None,
        batch_size=args.batch_size, samples_find_ext="png", samples_find_deep=False,
        isc=True, fid=True, kid=True, rng_seed=args.seed, isc_splits=10,
        kid_subsets=args.kid_subsets, kid_subset_size=args.kid_subset_size,
        save_cpu_ram=True, cache=args.cache_dir is not None,
        cache_root=str(args.cache_dir) if args.cache_dir else None, input2_cache_name=cache_key,
    )
    if not all(math.isfinite(value) for value in scores.values()):
        raise ArithmeticError(f"Non-finite metrics: {scores}")
    result = dict(samples=samples, reference=reference, settings=settings, metrics=scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False) as tmp:
        json.dump(result, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, args.output)
    print(args.output, json.dumps(scores), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kid-subset-size", type=int, default=100)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--weights", type=Path, help="local copy of official torch-fidelity Inception weights")
    parser.add_argument("--cache-dir", type=Path, help="cache reference Inception features across runs")
    score(parser.parse_args())


if __name__ == "__main__":
    main()
