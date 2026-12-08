"""Generate and score the team's SYSU checkpoint/temperature comparisons."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RUNS = {
    "large_edge_aug": ("sysu64_large_edge_aug", "edge", 64),
    "large_edge": ("sysu64_large_edge", "edge", 64),
    "large": ("sysu64_large", "constant", 64),
    "main": ("sysu64_main", "constant", 64),
    "edge": ("sysu64_edge", "edge", 64),
    "reflect": ("sysu64_reflect", "reflect", 64),
    "large_reflect": ("sysu64_large_reflect", "reflect", 64),
    "32": ("sysu32", "constant", 32),
}


def run(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoints", type=Path, nargs="+", default=[],
                     help="Directories containing the team's *_best.pt files")
    cli.add_argument("--results", type=Path, default=HERE / "results")
    cli.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    cli.add_argument("--temps", nargs="+", type=float, default=[0.7, 0.6, 0.8, 1.0])
    cli.add_argument("--count", type=int, default=1000)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--bn-iters", type=int, default=500)
    cli.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    cli.add_argument("--metric-device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--weights", type=Path, help="Offline copy of the official Inception weights")
    cli.add_argument("--cache-dir", type=Path, help="Reuse matched reference features between runs")
    cli.add_argument("--stage", choices=["both", "sample", "score"], default="both")
    args = cli.parse_args()
    metric_options = []
    if args.weights:
        metric_options.extend(["--weights", args.weights])
    if args.cache_dir:
        metric_options.extend(["--cache-dir", args.cache_dir])
    for name in args.runs:
        stem, padding, side = RUNS[name]
        filename = stem + "_best.pt"
        candidates = [d / filename for d in args.checkpoints if (d / filename).is_file()]
        if args.stage != "score" and len(candidates) != 1:
            cli.error(f"Expected one copy of {filename} in --checkpoints, found {len(candidates)}")
        reference = args.results / "references" / padding / f"{side}x{side}" / "test"
        for temp in args.temps:
            dest = args.results / "runs" / name / f"t{temp}"
            print(f"{name} at T={temp} ({args.stage})", flush=True)
            if args.stage != "score":
                run("sample.py", "--checkpoint", candidates[0], "--out", dest,
                    "--temperature", temp, "--count", args.count, "--seed", args.seed,
                    "--device", args.device, "--bn-iters", args.bn_iters)
            if args.stage != "sample":
                run("metrics.py", "--samples", dest / "images", "--reference", reference,
                    "--output", dest / "metrics.json", "--expected-count", args.count,
                    "--seed", args.seed, "--device", args.metric_device, *metric_options)


if __name__ == "__main__":
    main()
