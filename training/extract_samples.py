"""Save the sample grids NVAE logged to TensorBoard during training as PNG files.

NVAE's train.py writes a 4x4 grid of generated images at temperatures 0.7, 0.8, 0.9, 1.0
every time it validates (every 20 epochs in our runs). This pulls them out of the
TensorBoard event file, so no GPU or new sampling is needed.

Usage (login node is fine):
    python extract_samples.py ~/nvae_runs/eval-sysu64_main --out samples_sysu64 --at_epoch 980
    python extract_samples.py ~/nvae_runs/eval-sysu32 --out samples_sysu32 --at_epoch 380
Writes:
    samples_sysu64/final_t0.7.png ... final_t1.0.png      grids from the last logged step
    samples_sysu64/progress_t0.8.png                       grid at several points in training (one row per checkpoint)
"""
import argparse
import glob
import io
import os

import numpy as np
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

p = argparse.ArgumentParser()
p.add_argument("run_dir", help="NVAE save dir, e.g. ~/nvae_runs/eval-sysu64_main")
p.add_argument("--out", default="samples")
p.add_argument("--progress_temp", default="0.8")
p.add_argument("--progress_points", type=int, default=6)
p.add_argument("--at_epoch", type=int, nargs="*", default=[],
               help="also save grids logged right after these epochs (e.g. the best epoch)")
p.add_argument("--steps_per_epoch", type=int, default=38, help="1,232 train images / batch 32 = 38")
a = p.parse_args()

run_dir = os.path.expanduser(a.run_dir)
files = sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*")))
if not files:
    raise SystemExit(f"no TensorBoard event files in {run_dir}")
os.makedirs(a.out, exist_ok=True)

# A resumed run writes a second event file; merge all of them, later steps win.
images = {}
for f in files:
    acc = EventAccumulator(f, size_guidance={"images": 0})
    acc.Reload()
    for tag in acc.Tags().get("images", []):
        for ev in acc.Images(tag):
            images.setdefault(tag, {})[ev.step] = ev.encoded_image_string

tags = sorted(t for t in images if t.startswith("generated_"))
if not tags:
    raise SystemExit("no 'generated_*' images found")

for tag in tags:
    step = max(images[tag])
    img = Image.open(io.BytesIO(images[tag][step]))
    name = f"final_t{tag.split('_')[1]}.png"
    img.save(os.path.join(a.out, name))
    print(f"{name}: {tag} at global step {step} ({len(images[tag])} grids logged)")

for ep in a.at_epoch:
    target = (ep + 1) * a.steps_per_epoch  # grids are logged after training epoch ep
    for tag in tags:
        step = min(images[tag], key=lambda s: abs(s - target))
        name = f"epoch{ep}_t{tag.split('_')[1]}.png"
        Image.open(io.BytesIO(images[tag][step])).save(os.path.join(a.out, name))
    print(f"epoch{ep}_t*.png: grids at global step {step} (target {target})")

tag = f"generated_{a.progress_temp}"
steps = sorted(images[tag])
pick = [steps[int(round(i))] for i in np.linspace(0, len(steps) - 1, a.progress_points)]
rows = [np.array(Image.open(io.BytesIO(images[tag][s])).convert("RGB")) for s in pick]
Image.fromarray(np.concatenate(rows, axis=0)).save(os.path.join(a.out, f"progress_t{a.progress_temp}.png"))
print(f"progress_t{a.progress_temp}.png: rows = global steps {pick} (38 steps = 1 epoch)")
