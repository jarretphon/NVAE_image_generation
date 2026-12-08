"""Export the team's held-out SYSU images for evaluation and real/real checks."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from PIL import Image
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing.split import split_dataset


def export_variant(data, output, padding, side, canonical):
    variant = Path(padding) / f"{side}x{side}"
    root = data / variant
    destination = output / variant
    dataset, splits = split_dataset(str(root), seed=42)
    ids = [Path(name).relative_to(root) for name, _ in dataset.samples]
    if canonical is not None and ids != canonical:
        raise ValueError(f"{root}: image IDs or their order differ across versions")
    if {k: len(v) for k, v in splits.items()} != {"train": 1232, "val": 154, "test": 155}:
        raise ValueError(f"Unexpected split counts in {root}")
    if len(set(i for indices in splits.values() for i in indices)) != len(ids):
        raise ValueError("Split indices overlap or omit images")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "export"
        # Prefix the category because the processed filenames repeat across classes.
        for split in ("test", "val"):
            target = staged / split
            target.mkdir(parents=True)
            files = {}
            for index in sorted(splits[split]):
                rel = ids[index]
                source = root / rel
                with Image.open(source) as img:
                    if img.mode != "RGB" or img.size != (side, side) or img.format != "PNG":
                        raise ValueError(f"Invalid source image: {source}")
                name = f"{rel.parent.name}__{rel.name}"
                shutil.copyfile(source, target / name)
                files[name] = dict(source=rel.as_posix(), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            manifest = dict(split=split, split_seed=42, padding=padding, resolution=side,
                            count=len(files), sklearn=sklearn.__version__, files=files)
            (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if destination.exists():
            # An interrupted or older export must never silently contribute extra images.
            previous = {f.relative_to(destination) for f in destination.rglob("*") if f.is_file()}
            expected = {f.relative_to(staged) for f in staged.rglob("*") if f.is_file()}
            if previous != expected or any((destination / f).read_bytes() != (staged / f).read_bytes()
                                           for f in expected):
                raise ValueError(f"Different existing reference export: {destination}. Choose a fresh output.")
        else:
            staged.rename(destination)
    print(f"{destination}: 155 test and 154 validation images", flush=True)
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "sysu-shape-dataset-processed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    canonical = None
    for padding, side in [("edge", 64), ("constant", 64), ("reflect", 64), ("constant", 32)]:
        canonical = export_variant(args.data.resolve(), args.output, padding, side, canonical)


if __name__ == "__main__":
    main()
