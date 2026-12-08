"""Plot NVAE training curves from its log.txt (for the report's "loss curves" figure).

Usage (on Rivanna, inside the nvae env):
    python plot_curves.py ~/nvae_runs/eval-sysu64_main/log.txt  [--res 64]  [--out curves_sysu64.png]

What it plots:
  left:  training NELBO per epoch (the loss NVAE minimizes; nats per image, lower is better)
  right: validation bits/dim (logged every 20 epochs once epochs > 50; lower is better)
Training NELBO is converted to bits/dim too, so both panels share units:
    bits/dim = NELBO / (ln 2 * 3 * res * res)
"""
import argparse
import math
import re

import matplotlib

matplotlib.use("Agg")  # no display on Rivanna compute/login nodes
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("log")
p.add_argument("--res", type=int, default=64, help="image resolution used in training")
p.add_argument("--out", default="training_curves.png")
a = p.parse_args()

epoch, train, valid = None, {}, {}
for line in open(a.log):
    if m := re.search(r"\bepoch (\d+)\s*$", line):
        epoch = int(m.group(1))
    elif m := re.search(r"train_nelbo ([-\d.eE+]+)", line):
        train[epoch] = float(m.group(1))
    elif m := re.search(r"valid bpd elbo ([-\d.eE+]+)", line):
        valid[epoch] = float(m.group(1))

if not train:
    raise SystemExit("No 'train_nelbo' lines found: is this NVAE's log.txt?")

to_bpd = 1.0 / (math.log(2) * 3 * a.res * a.res)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ep = sorted(train)
ax1.plot(ep, [train[e] * to_bpd for e in ep], color="tab:blue")
ax1.set(xlabel="Epoch", ylabel="Training NELBO (bits/dim)", title="Training loss")
ax1.grid(alpha=0.3)
if valid:
    ev = sorted(valid)
    ax2.plot(ev, [valid[e] for e in ev], "o-", color="tab:orange")
    best = min(ev, key=lambda e: valid[e])
    ax2.axvline(best, ls="--", color="gray", lw=1)
    ax2.annotate(f"best: epoch {best}\n{valid[best]:.3f} bits/dim", (best, valid[best]),
                 textcoords="offset points", xytext=(8, 12), fontsize=9)
ax2.set(xlabel="Epoch", ylabel="Validation bits/dim", title="Validation (held-out 154 images)")
ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(a.out, dpi=200)

print(f"epochs logged: {len(train)} (last = {ep[-1]})")
print(f"final training NELBO: {train[ep[-1]]:.1f} nats/image = {train[ep[-1]] * to_bpd:.3f} bits/dim")
if valid:
    print(f"validation bits/dim: first {valid[min(valid)]:.3f} (epoch {min(valid)}), "
          f"best {valid[best]:.3f} (epoch {best}), last {valid[max(valid)]:.3f} (epoch {max(valid)})")
print(f"saved {a.out}")
