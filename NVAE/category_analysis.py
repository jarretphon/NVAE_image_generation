"""Category classifier on real SYSU-Shapes images + category analysis of NVAE samples.

Classifier: multinomial logistic regression on 2048-d Inception-v3 pool features
(torch-fidelity "inception-v3-compat", the same network and weights used for FID/KID/IS).
Trained on the seed-42 train split, C chosen on val, reported on the 155-image test split.

Usage: python category_analysis.py FEATS_DIR SPLITS_JSON DATA_ROOT OUT_DIR
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy.stats import chisquare
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

FEATS, SPLITS, ROOT, OUT = map(Path, sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True); (OUT / "audit").mkdir(exist_ok=True)
sp = json.load(open(SPLITS))
CLASSES = sp["edge_64"]["classes"]; K = len(CLASSES)
VARIANTS = ["edge_64", "constant_64", "reflect_64", "constant_32"]
RUN_VARIANT = {"large_edge_aug": "edge_64", "large_edge": "edge_64", "edge": "edge_64", "large": "constant_64",
               "main": "constant_64", "large_reflect": "reflect_64", "reflect": "reflect_64", "32": "constant_32"}
RUN_ORDER = list(RUN_VARIANT)
TEMPS = ["t0.6", "t0.7", "t0.8", "t1.0"]
SEED = 42

# ---------------- real data ----------------
real = {}
for v in VARIANTS:
    z = np.load(FEATS / f"real_{v}.npz")
    real[v] = (z["feats"], np.array(sp[v]["targets"]))
# sanity: feature file order equals ImageFolder order used by split_dataset
for v in VARIANTS:
    z = np.load(FEATS / f"real_{v}.npz")
    fp = [p.split("sysu-shape-dataset-processed/")[-1] for p in z["paths"]]
    assert fp == sp[v]["paths"], f"order mismatch {v}"
idx = sp["edge_64"]["split"]  # identical across variants (checked when splits.json was built)


def stack(split):
    X = np.concatenate([real[v][0][idx[split]] for v in VARIANTS])
    y = np.concatenate([real[v][1][idx[split]] for v in VARIANTS])
    return X, y


Xtr, ytr = stack("train"); Xva, yva = stack("val")
grid = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
val_acc = {}
for C in grid:
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=SEED))
    m.fit(Xtr, ytr); val_acc[C] = accuracy_score(yva, m.predict(Xva))
C_best = max(grid, key=lambda c: (val_acc[c], -c))
clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_best, max_iter=5000, random_state=SEED)).fit(Xtr, ytr)

# Confidence threshold: 5th percentile of max-probability on correctly classified real val images
# (i.e. 95% of correctly recognized real images clear it). Chosen on val, never on test.
pva = clf.predict_proba(Xva)
tau = float(np.quantile(pva.max(1)[pva.argmax(1) == yva], 0.05))

rep = {"feature_extractor": "torch-fidelity inception-v3-compat pool3 (2048-d), FID weights sha256 6726825d...",
       "classifier": "StandardScaler + multinomial LogisticRegression", "C_grid_val_acc": val_acc, "C": C_best,
       "train_images": int(len(ytr)), "train_note": "seed-42 train split (1,232 objects) x 4 variants (edge/constant/reflect 64px, constant 32px)",
       "class_mapping": {i: c for i, c in enumerate(CLASSES)}, "confidence_threshold": tau,
       "threshold_rule": "5th percentile of max softmax probability among correctly classified real validation images",
       "test": {}}
lines = []
for v in VARIANTS:
    X, y = real[v][0][idx["test"]], real[v][1][idx["test"]]
    p = clf.predict_proba(X); yh = p.argmax(1); conf = p.max(1)
    keep = conf >= tau
    rep["test"][v] = {"n": int(len(y)), "accuracy": accuracy_score(y, yh),
                      "frac_above_tau": float(keep.mean()), "accuracy_above_tau": accuracy_score(y[keep], yh[keep]),
                      "confusion_matrix": confusion_matrix(y, yh, labels=range(K)).tolist(),
                      "per_class": classification_report(y, yh, target_names=CLASSES, output_dict=True)}
    lines.append(f"== test {v}: acc {rep['test'][v]['accuracy']:.3f}; above tau {keep.mean():.3f} with acc {rep['test'][v]['accuracy_above_tau']:.3f}\n"
                 + classification_report(y, yh, target_names=CLASSES, digits=3))
json.dump(rep, open(OUT / "classifier_report.json", "w"), indent=2)
(OUT / "classifier_report.txt").write_text(
    f"C={C_best} (val acc by C: {val_acc})\nthreshold tau={tau:.3f}\n\n" + "\n".join(lines))

# confusion matrix figure (edge 64 test, the padding of the two headline runs)
cm = np.array(rep["test"]["edge_64"]["confusion_matrix"])
fig, ax = plt.subplots(figsize=(4.2, 3.8))
ax.imshow(cm, cmap="Blues")
for i in range(K):
    for j in range(K):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
ax.set_xticks(range(K), CLASSES, rotation=35, ha="right"); ax.set_yticks(range(K), CLASSES)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Held-out test (edge, 64px): acc {rep['test']['edge_64']['accuracy']:.1%}", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "figures/classifier_confusion_edge64.png", dpi=200); plt.close(fig)

# ---------------- generated samples ----------------
sys.path.insert(0, str(Path(__file__).parent))
from noise_score import score as noise_score
# Impulse-noise artifact flag: noise score above the maximum seen on any real image of the same padding/resolution.
noise_max = {v: max(noise_score(ROOT / "sysu-shape-dataset-processed" / p) for p in sp[v]["paths"]) for v in VARIANTS}
rep["noise_artifact_threshold_by_variant"] = noise_max
json.dump(rep, open(OUT / "classifier_report.json", "w"), indent=2)

prior_counts = np.bincount(real["edge_64"][1][idx["train"]], minlength=K)
prior = prior_counts / prior_counts.sum()
rows, summ = [], []
for t in TEMPS:
    for r in RUN_ORDER:
        f = FEATS / f"gen_{r}_{t}.npz"
        if not f.exists():
            continue
        z = np.load(f); p = clf.predict_proba(z["feats"]); yh = p.argmax(1); conf = p.max(1)
        amb = conf < tau
        ns = np.array([noise_score(ROOT / str(pp)) for pp in z["paths"]])
        noisy = ns > noise_max[RUN_VARIANT[r]]
        for path, k, c, pr, nsi in zip(z["paths"], yh, conf, p, ns):
            rows.append({"run": r, "temperature": float(t[1:]), "filename": Path(str(path)).name,
                         "predicted": CLASSES[k], "confidence": round(float(c), 4), "ambiguous": bool(c < tau),
                         "noise_score": round(float(nsi), 4), "noise_artifact": bool(nsi > noise_max[RUN_VARIANT[r]]),
                         **{f"p_{cl}": round(float(q), 4) for cl, q in zip(CLASSES, pr)}})
        hard = np.bincount(yh, minlength=K) / len(yh)
        confd = np.bincount(yh[~amb], minlength=K)
        chi = chisquare(confd, prior * confd.sum()) if confd.sum() > 0 else None
        s = {"run": r, "padding_res": RUN_VARIANT[r], "temperature": float(t[1:]), "n": len(yh),
             "ambiguous_frac": float(amb.mean()), "mean_confidence": float(conf.mean()),
             "noise_artifact_frac": float(noisy.mean())}
        for i, cl in enumerate(CLASSES):
            s[f"all_{cl}"] = float(hard[i])
        for i, cl in enumerate(CLASSES):
            s[f"confident_{cl}"] = float(confd[i] / max(confd.sum(), 1))
        s["n_confident"] = int(confd.sum())
        s["tv_distance_confident_vs_real"] = float(0.5 * np.abs(confd / max(confd.sum(), 1) - prior).sum())
        s["chi2_confident_vs_real"] = float(chi.statistic) if chi else np.nan
        s["chi2_p"] = float(chi.pvalue) if chi else np.nan
        s["classes_missing_among_confident"] = ",".join(cl for i, cl in enumerate(CLASSES) if confd[i] == 0)
        summ.append(s)
pred = pd.DataFrame(rows); pred.to_csv(OUT / "generated_predictions.csv", index=False)
S = pd.DataFrame(summ); S.to_csv(OUT / "category_summary.csv", index=False)
pd.DataFrame({"category": CLASSES, "train_count": prior_counts, "train_frac": prior}).to_csv(OUT / "real_class_prior.csv", index=False)

# ---------------- figures ----------------
# 1. category proportions at T=0.7: real vs large_edge vs large_edge_aug (confident + ambiguous stacked)
cols = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
t7 = S[S.temperature == 0.7].set_index("run")
bars = [("Real (train)", prior, 0.0)]
for r in ["large_edge", "large_edge_aug"]:
    if r in t7.index:
        a = t7.loc[r, "ambiguous_frac"]
        bars.append((r, np.array([t7.loc[r, f"confident_{c}"] for c in CLASSES]) * (1 - a), a))
fig, ax = plt.subplots(figsize=(6.2, 2.9))
for yi, (lab, fr, a) in enumerate(bars):
    left = 0
    for i, cl in enumerate(CLASSES):
        ax.barh(yi, fr[i], left=left, color=cols[i], label=cl if yi == 0 else None, edgecolor="white", linewidth=0.6)
        if fr[i] > 0.05:
            ax.text(left + fr[i] / 2, yi, f"{fr[i]:.0%}", ha="center", va="center", fontsize=8, color="white")
        left += fr[i]
    if a > 0:
        ax.barh(yi, a, left=left, color="#BBBBBB", label="ambiguous" if yi == 1 else None, edgecolor="white", linewidth=0.6)
        ax.text(left + a / 2, yi, f"{a:.0%}", ha="center", va="center", fontsize=8)
ax.set_yticks(range(len(bars)), [b[0] for b in bars]); ax.invert_yaxis(); ax.set_xlim(0, 1)
ax.set_xlabel("Share of images"); ax.set_title("Predicted category mix, T = 0.7 (1,000 samples per model)", fontsize=10)
ax.legend(ncol=6, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "figures/category_mix_t07.png", dpi=200); plt.close(fig)

# 2. ambiguous fraction vs temperature, all runs
fig, ax = plt.subplots(figsize=(5, 3.2))
for r in RUN_ORDER:
    d = S[S.run == r].sort_values("temperature")
    if len(d):
        hl = r in ("large_edge", "large_edge_aug")
        ax.plot(d.temperature, d.ambiguous_frac, marker="o", ms=3.5, lw=2 if hl else 1, alpha=1 if hl else 0.55, label=r)
ax.set_xlabel("Latent temperature"); ax.set_ylabel("Ambiguous share (conf < τ)")
ax.set_xticks([0.6, 0.7, 0.8, 1.0]); ax.grid(alpha=0.25); ax.legend(fontsize=7, ncol=2, frameon=False)
for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "figures/ambiguous_vs_temperature.png", dpi=200); plt.close(fig)


# 3. example grids: most confident per class, and most ambiguous, for a run at T=0.7
def grid_fig(run, fname, n=8):
    # Random (seed 0) confident samples per predicted class, plus random ambiguous samples.
    # Random rather than top-confidence so the figure is representative of each label.
    d = pred[(pred.run == run) & (pred.temperature == 0.7)]
    img_dir = ROOT / "evaluation/results/runs" / run / "t0.7" / "images"
    pick = lambda dd: dd.sample(n=min(n, len(dd)), random_state=0)
    rowsets = [(cl, pick(d[(d.predicted == cl) & ~d.ambiguous])) for cl in CLASSES]
    rowsets.append(("ambiguous", pick(d[d.ambiguous])))
    fig, axs = plt.subplots(len(rowsets), n, figsize=(n * 0.95, len(rowsets) * 1.05))
    for ri, (lab, dd) in enumerate(rowsets):
        for ci in range(n):
            a = axs[ri, ci]; a.set_xticks([]); a.set_yticks([])
            for s_ in a.spines.values(): s_.set_visible(False)
            if ci < len(dd):
                rr = dd.iloc[ci]; a.imshow(Image.open(img_dir / rr.filename))
                a.set_title(f"{rr.confidence:.2f}" if lab != "ambiguous" else f"{rr.predicted[:4]} {rr.confidence:.2f}", fontsize=5.5, pad=1)
        axs[ri, 0].set_ylabel(lab, fontsize=7, rotation=0, ha="right", va="center")
    fig.suptitle(f"{run}, T = 0.7: random confident samples per predicted class (confidence shown); bottom row = random ambiguous", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.2, w_pad=0.1); fig.savefig(OUT / "figures" / fname, dpi=200); plt.close(fig)


for r in ["large_edge_aug", "large_edge"]:
    grid_fig(r, f"examples_{r}_t07.png")

# ---------------- human audit sheet ----------------
# 20 random (seed 0) confident images per predicted class + 20 ambiguous, per headline run at T=0.7.
# Rows are shuffled so the reviewer cannot see the predicted label in order; fill human_label blind.
aud = []
for r in ["large_edge", "large_edge_aug"]:
    d = pred[(pred.run == r) & (pred.temperature == 0.7)]
    for cl in CLASSES:
        dd = d[(d.predicted == cl) & ~d.ambiguous]
        aud.append(dd.sample(n=min(20, len(dd)), random_state=0))
    dd = d[d.ambiguous]; aud.append(dd.sample(n=min(20, len(dd)), random_state=0))
aud = pd.concat(aud).sample(frac=1, random_state=1).reset_index(drop=True)
aud.insert(0, "audit_id", range(1, len(aud) + 1))
aud["human_label"] = ""
# Blind sheet (what the reviewer fills) and a separate key (predictions), joined later by score_audit.py
aud[["audit_id", "human_label"]].to_csv(OUT / "audit/audit_sheet.csv", index=False)
aud[["audit_id", "run", "temperature", "filename", "predicted", "confidence", "ambiguous"]].to_csv(
    OUT / "audit/audit_key.csv", index=False)
for page, start in enumerate(range(0, len(aud), 40)):
    chunk = aud.iloc[start:start + 40]
    fig, axs = plt.subplots(5, 8, figsize=(8 * 1.1, 5 * 1.2))
    for a in axs.flat:
        a.axis("off")
    for a, (_, rr) in zip(axs.flat, chunk.iterrows()):
        a.imshow(Image.open(ROOT / "evaluation/results/runs" / rr.run / "t0.7" / "images" / rr.filename))
        a.set_title(f"#{rr.audit_id}", fontsize=7, pad=1)
    fig.tight_layout(h_pad=0.3, w_pad=0.2); fig.savefig(OUT / f"audit/audit_page_{page + 1:02d}.png", dpi=150); plt.close(fig)

# ---------------- LaTeX rows ----------------
tex = ["% run & T & " + " & ".join(CLASSES) + " & ambiguous & TV \\\\"]
tex.append("Real (train) & -- & " + " & ".join(f"{x*100:.1f}" for x in prior) + " & -- & -- \\\\")
for _, s in S[S.temperature == 0.7].iterrows():
    shares = [s[f"confident_{c}"] * (1 - s.ambiguous_frac) * 100 for c in CLASSES]
    tex.append(f"{s.run.replace('_', chr(92)+'_')} & 0.7 & " + " & ".join(f"{x:.1f}" for x in shares)
               + f" & {s.ambiguous_frac*100:.1f} & {s.tv_distance_confident_vs_real:.2f} \\\\")
(OUT / "category_rows_t07.tex").write_text("\n".join(tex) + "\n")
print(open(OUT / "classifier_report.txt").read()[:3000])
print(S[["run", "temperature", "ambiguous_frac"] + [f"confident_{c}" for c in CLASSES] + ["tv_distance_confident_vs_real", "chi2_p"]].round(3).to_string())
