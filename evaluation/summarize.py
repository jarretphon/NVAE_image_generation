"""Collect completed metric runs and make deterministic SYSU-Shape sample grids."""
import argparse
import csv
import json
import math
from pathlib import Path

from PIL import Image


RUN_ORDER = ("large_edge_aug", "large_edge", "large", "main",
             "edge", "reflect", "large_reflect", "32")
SCORES = {
    "fid": "frechet_inception_distance",
    "kid_mean": "kernel_inception_distance_mean",
    "kid_std": "kernel_inception_distance_std",
    "is_mean": "inception_score_mean",
    "is_std": "inception_score_std",
}
SAMPLING_FIELDS = (
    "checkpoint", "checkpoint_sha256", "epoch", "padding", "resolution",
    "temperature", "seed", "count", "batch_size", "bn_iters", "bn_batch_size", "device",
)
METRIC_FIELDS = (
    "reference_count", "reference_sha256", "sample_sha256",
    "metric_seed", "kid_subsets", "kid_subset_size", "isc_splits",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric_row(directory, sample):
    metric = read_json(directory / "metrics.json")
    reference = metric["reference"]
    if any(metric["samples"].get(key) != value for key, value in sample.items()):
        raise ValueError(f"Metrics were computed from a different sampling manifest at {directory}")
    if (reference["resolution"] != sample["resolution"]
            or reference["padding"] != sample["padding"]
            or reference["split"] != "test" or reference["split_seed"] != 42
            or reference["count"] != 155):
        raise ValueError(f"Metrics and expected test protocol disagree at {directory}")
    row = {key: sample[key] for key in SAMPLING_FIELDS}
    row.update(
        run=directory.parent.name,
        reference_count=reference["count"],
        reference_sha256=reference["sha256"],
        sample_sha256=metric["samples"]["sha256"],
        metric_seed=metric["settings"]["seed"],
    )
    row.update({key: metric["settings"][key] for key in
                ("kid_subsets", "kid_subset_size", "isc_splits")})
    for name, key in SCORES.items():
        value = metric["metrics"][key]
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {key} at {directory}")
        row[name] = value
    return row


def write_tables(rows, output):
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run", *SAMPLING_FIELDS, *METRIC_FIELDS, *SCORES])
        writer.writeheader()
        writer.writerows(rows)

    with (output / "metrics_rows.tex").open("w", encoding="utf-8") as f:
        f.write("% Columns: run, temperature, generated N, FID, KID x 1000, IS.\n")
        for row in rows:
            run = row["run"].replace("_", r"\_")
            kid = f"${1000 * row['kid_mean']:.2f} \\pm {1000 * row['kid_std']:.2f}$"
            isc = f"${row['is_mean']:.2f} \\pm {row['is_std']:.2f}$"
            fields = (run, f"{row['temperature']:.1f}", str(row["count"]),
                      f"{row['fid']:.2f}", kid, isc)
            f.write(" & ".join(fields) + r" \\" + "\n")


def make_grid(groups, count, destination):
    # Sample IDs are assigned in draw order. The same first IDs are used for both models.
    columns = 5
    tile, gap = 128, 4
    rows_per_group = math.ceil(count / columns)
    width = columns * tile + (columns - 1) * gap
    rows = rows_per_group * len(groups)
    group_gap = 12
    height = rows * tile + (rows - 1) * gap + (len(groups) - 1) * group_gap
    canvas = Image.new("RGB", (width, height), "white")
    for group_idx, directory in enumerate(groups):
        for idx in range(count):
            path = directory / "images" / f"{idx:06d}.png"
            with Image.open(path) as im:
                resized = im.convert("RGB").resize((tile, tile), Image.Resampling.NEAREST)
            row, column = divmod(idx, columns)
            y = (group_idx * rows_per_group + row) * (tile + gap) + group_idx * group_gap
            canvas.paste(resized, (column * (tile + gap), y))
    canvas.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Root containing run/t*/manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure-run", default="large_edge_aug", choices=RUN_ORDER)
    parser.add_argument("--figure-temperature", type=float, default=0.7)
    args = parser.parse_args()

    settings = {}
    rows = []
    for run in RUN_ORDER:
        for path in sorted((args.runs / run).glob("t*/manifest.json")):
            directory = path.parent
            manifest = read_json(path)
            temperature = manifest["temperature"]
            expected_name = f"sysu64_{run}_best.pt" if run != "32" else "sysu32_best.pt"
            if manifest["checkpoint"] != expected_name or float(directory.name[1:]) != temperature:
                raise ValueError(f"Checkpoint or temperature disagrees with run directory at {path}")
            key = (run, temperature)
            if key in settings:
                raise ValueError(f"Duplicate result for {key}")
            settings[key] = (directory, manifest)
            if (directory / "metrics.json").is_file():
                rows.append(metric_row(directory, manifest))
    if not settings:
        parser.error(f"No completed sampling manifests under {args.runs}")
    rows.sort(key=lambda r: (RUN_ORDER.index(r["run"]), r["temperature"]))
    args.output.mkdir(parents=True, exist_ok=True)
    write_tables(rows, args.output)
    print(f"{len(rows)} scored of {len(settings)} sampled settings; wrote tables to {args.output}")

    selected = settings.get((args.figure_run, args.figure_temperature))
    if selected and selected[1]["count"] >= 20:
        make_grid([selected[0]], 20, args.output / "samples_grid.png")
        print(f"samples_grid.png: {args.figure_run} at T={args.figure_temperature:g}, draws 0–19")
    pair = [settings.get((run, args.figure_temperature)) for run in ("large_edge", "large_edge_aug")]
    if all(item and item[1]["count"] >= 10 for item in pair):
        for key in ("temperature", "seed", "batch_size", "bn_iters", "bn_batch_size",
                    "device", "resolution", "padding"):
            if pair[0][1][key] != pair[1][1][key]:
                raise ValueError(f"Crop figure settings disagree on {key}")
        make_grid([item[0] for item in pair], 10, args.output / "crop_comparison.png")
        print(f"crop_comparison.png: top two rows without crops, bottom two with crops, "
              f"T={args.figure_temperature:g}, draws 0–9 from each")


if __name__ == "__main__":
    main()
