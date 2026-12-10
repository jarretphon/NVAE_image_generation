"""Record seed-42 split_dataset indices and ImageFolder order for each real-image variant.
Usage: python make_splits.py HANDOFF_ROOT splits.json   (HANDOFF_ROOT = unzipped NVAE_member3_handoff)"""
import sys, json
sys.path.insert(0, sys.argv[1])
from preprocessing.split import split_dataset

out = {}
for pad, res in [("edge", 64), ("constant", 64), ("reflect", 64), ("constant", 32)]:
    ds, sp = split_dataset(f"{sys.argv[1]}/sysu-shape-dataset-processed/{pad}/{res}x{res}", seed=42)
    out[f"{pad}_{res}"] = {"paths": [p.replace("\\", "/").split("processed/")[1] for p, _ in ds.samples],
                           "targets": ds.targets, "classes": ds.classes, "split": sp}
assert all(out[k]["split"] == out["edge_64"]["split"] for k in out)
json.dump(out, open(sys.argv[2], "w"))
