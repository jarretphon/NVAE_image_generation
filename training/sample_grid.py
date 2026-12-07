"""Generate sample grids from a trained NVAE checkpoint.

For each temperature, batch-norm statistics are re-estimated at that temperature
(as in evaluate.py --readjust_bn), then a grid of samples is saved twice:
  *_mean.png    decoder mean for each pixel (smooth; recommended for figures)
  *_sample.png  a random draw from the decoder's per-pixel distribution (as in evaluate.py)

Usage (on a GPU node, from NVAE/):
    python ../training/sample_grid.py --checkpoint ~/nvae_runs/eval-sysu64_main/checkpoint_best.pt \
        --out ../samples_bn_sysu64 --temps 0.5 0.6 0.7 0.8 1.0
"""
import argparse
import os

import sys

import torch
import torch.distributed as dist
from torch.cuda.amp import autocast
from torchvision.utils import save_image

# Make NVAE's modules importable whether this script sits in the repository root
# or in training/, and whichever folder it is run from.
_here = os.path.dirname(os.path.abspath(__file__))
for _d in (os.getcwd(), os.path.join(_here, "NVAE"), os.path.join(_here, "..", "NVAE")):
    if os.path.exists(os.path.join(_d, "model.py")):
        sys.path.insert(0, os.path.abspath(_d))
        break

import utils  # noqa: E402
from model import AutoEncoder  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--out", required=True)
p.add_argument("--temps", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 1.0])
p.add_argument("--n", type=int, default=64, help="number of images per grid (square number)")
p.add_argument("--bn_iters", type=int, default=500, help="sampling passes to re-estimate BN statistics")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "6030")
dist.init_process_group(backend="nccl", init_method="env://", rank=0, world_size=1)

ckpt = torch.load(os.path.expanduser(a.checkpoint), map_location="cpu", weights_only=False)
args = ckpt["args"]
model = AutoEncoder(args, None, utils.get_arch_cells(args.arch_instance))
os.makedirs(a.out, exist_ok=True)
print(f"checkpoint epoch {ckpt['epoch']}, dataset {args.dataset}")

nrow = int(a.n ** 0.5)
for t in a.temps:
    model.load_state_dict(ckpt["state_dict"], strict=False)  # fresh BN statistics for each temperature
    model = model.cuda()
    torch.manual_seed(a.seed)
    model.train()
    with torch.no_grad(), autocast():
        for _ in range(a.bn_iters):
            model.sample(16, t)
    model.eval()
    torch.manual_seed(a.seed)
    with torch.no_grad(), autocast():
        output = model.decoder_output(model.sample(a.n, t))
        mean, draw = output.mean(), output.sample(t)
    save_image(mean.float(), os.path.join(a.out, f"t{t}_mean.png"), nrow=nrow, padding=1)
    save_image(draw.float(), os.path.join(a.out, f"t{t}_sample.png"), nrow=nrow, padding=1)
    print(f"T={t}: saved t{t}_mean.png and t{t}_sample.png")
