"""Score the blind human audit against the classifier's labels.

Fill audit/audit_sheet.csv's human_label column with one of:
    airplane, bicycle, boat, car, motorbike, unrecognizable
looking only at audit/audit_page_*.png (numbers match audit_id). Then run:
    python score_audit.py category_analysis/audit
Prints, per run: precision of each confident predicted label (share the human agreed with),
and what humans called the images the classifier marked ambiguous.
"""
import sys
from pathlib import Path
import pandas as pd

d = Path(sys.argv[1])
s = pd.read_csv(d / "audit_sheet.csv"); k = pd.read_csv(d / "audit_key.csv")
m = k.merge(s, on="audit_id")
m["human_label"] = m.human_label.astype(str).str.strip().str.lower()
m = m[m.human_label.isin(["airplane", "bicycle", "boat", "car", "motorbike", "unrecognizable"])]
print(f"{len(m)} labeled of {len(k)}\n")
out = []
for run, g in m.groupby("run"):
    conf = g[~g.ambiguous]
    for cl, gg in conf.groupby("predicted"):
        out.append({"run": run, "predicted": cl, "n": len(gg), "human_agrees": (gg.human_label == cl).mean(),
                    "human_unrecognizable": (gg.human_label == "unrecognizable").mean()})
    amb = g[g.ambiguous]
    if len(amb):
        out.append({"run": run, "predicted": "ambiguous", "n": len(amb), "human_agrees": float("nan"),
                    "human_unrecognizable": (amb.human_label == "unrecognizable").mean()})
r = pd.DataFrame(out)
print(r.round(2).to_string(index=False))
r.to_csv(d / "audit_results.csv", index=False)
