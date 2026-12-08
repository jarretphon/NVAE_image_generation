"""Draw unconditional SYSU-Shape samples from a trained NVAE checkpoint."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NVAE"))
from model import AutoEncoder


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.inference_mode()
def generate(args):
    device = choose_device(args.device)
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    training = checkpoint["args"]
    resolution = int(training.dataset.removeprefix("sysu_"))
    variant = Path(training.data)
    padding = variant.parent.name
    if padding not in {"constant", "edge", "reflect"} or variant.name != f"{resolution}x{resolution}":
        raise ValueError(f"Unrecognized SYSU-Shape reference data path in checkpoint: {variant}")

    manifest = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
        "epoch": int(checkpoint["epoch"]),
        "resolution": resolution,
        "padding": padding,
        "temperature": args.temperature,
        "seed": args.seed,
        "count": args.count,
        "batch_size": args.batch_size,
        "bn_iters": args.bn_iters,
        "bn_batch_size": args.bn_batch_size,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "decoder": "random draw at decoder temperature 1.0",
        "precision": "float32",
    }
    if args.out.exists():
        existing_manifest = args.out / "manifest.json"
        expected = {f"{index:06d}.png" for index in range(args.count)}
        if (existing_manifest.is_file() and json.loads(existing_manifest.read_text()) == manifest
                and {f.name for f in (args.out / "images").iterdir() if f.is_file()} == expected):
            print(f"Found complete matching run at {args.out}")
            return
        raise FileExistsError(f"Output path already exists with different or incomplete contents: {args.out}")

    model = AutoEncoder(training, None, checkpoint["arch_instance"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    model.to(device)
    print(f"Re-estimating batch normalization on {device} ({args.bn_iters} batches)", flush=True)
    model.train()
    torch.manual_seed(args.seed)
    for _ in range(args.bn_iters):
        model.sample(args.bn_batch_size, args.temperature)
    model.eval()
    # Separate the sampling stream from the number of BN updates.
    torch.manual_seed(args.seed + 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Publish images and metadata together. Interrupted runs never appear complete.
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".sampling-") as tmp:
        run = Path(tmp) / "run"
        images = run / "images"
        images.mkdir(parents=True)
        for start in range(0, args.count, args.batch_size):
            size = min(args.batch_size, args.count - start)
            logits = model.sample(size, args.temperature)
            # Match evaluate.py: temperature adjusts the latent prior; the decoder
            # then draws RGB pixels with its default distribution parameters.
            batch = model.decoder_output(logits).sample().cpu()
            if batch.shape != (size, 3, resolution, resolution) or not torch.isfinite(batch).all():
                raise ValueError("NVAE returned invalid RGB samples")
            if batch.min() < 0 or batch.max() > 1:
                raise ValueError("NVAE sample values fell outside [0, 1]")
            pixels = batch.mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
            for index, array in enumerate(pixels, start):
                Image.fromarray(array).save(images / f"{index:06d}.png")
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        run.rename(args.out)
    print(f"Wrote {args.count} RGB images to {args.out / 'images'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new run directory (images/ and manifest.json)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--count", type=positive_int, default=1000)
    parser.add_argument("--seed", type=int, default=42, help="BN seed; images use seed + 1")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--bn-iters", type=positive_int, default=500)
    parser.add_argument("--bn-batch-size", type=positive_int, default=16)
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("temperature must be finite and positive")
    generate(args)
