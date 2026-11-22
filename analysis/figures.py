"""Phase 2, step 2: report figures (PNG 300 dpi + PDF), readable in black-and-white print.

Usage: python3 -I figures.py <out_dir> <dataset_csv>
Reads only the tables written by analyse.py (which come from the raw run JSONs).
B&W safety: every model has a hatch (bars) or marker shape (points) as well as a colour,
heatmaps use a single-hue light->dark ramp, and in-domain cells are outlined.
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Patch

OUT, CSV = sys.argv[1:3]
T, F = f"{OUT}/tables", f"{OUT}/figures"; os.makedirs(F, exist_ok=True)
DOM = ["News", "Review", "Social"]; CLS = ["Negative", "Neutral", "Positive"]
MODELS = ["banglabert", "xlmr", "mbert", "mdistilbert", "tfidf_lr"]
NAME = {"banglabert": "BanglaBERT", "xlmr": "XLM-R", "mbert": "mBERT", "mdistilbert": "mDistilBERT", "tfidf_lr": "TF-IDF + LR"}
COL = {"banglabert": "#2a78d6", "xlmr": "#eb6834", "mbert": "#1baf7a", "mdistilbert": "#eda100", "tfidf_lr": "#8a8984"}
HAT = {"banglabert": "", "xlmr": "////", "mbert": "\\\\\\\\", "mdistilbert": "xxx", "tfidf_lr": "..."}
MRK = {"banglabert": "o", "xlmr": "s", "mbert": "^", "mdistilbert": "D"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "hatch.linewidth": 0.6, "hatch.color": "#0b0b0b", "legend.frameon": False, "savefig.dpi": 300,
    "pdf.fonttype": 42})

def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(f"{F}/{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)

mat = pd.read_csv(f"{T}/matrix_macro_f1_tidy.csv")
S = pd.read_csv(f"{T}/summary_by_model.csv").set_index("model")
drop = pd.read_csv(f"{T}/domain_drop_tidy.csv")
E = pd.read_csv(f"{T}/efficiency_tidy.csv").set_index("model")

# ---------- Fig 1: 3x3 heatmaps ----------
cmap = LinearSegmentedColormap.from_list("blues", BLUES)
vmin, vmax = 0.45, 0.85
fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.9))
for ax, m in zip(axes.flat, MODELS):
    sub = mat[mat.model == m]
    M = sub.pivot(index="train", columns="test", values="mean").loc[DOM, DOM].values
    Sd = sub.pivot(index="train", columns="test", values="std").loc[DOM, DOM].values
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(3):
        for j in range(3):
            dark = (M[i, j] - vmin) / (vmax - vmin) > 0.55
            txt = f"{M[i, j]:.3f}" + (f"\n±{Sd[i, j]:.3f}" if m != "tfidf_lr" else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="white" if dark else INK,
                    fontweight="bold" if i == j else "normal")
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    ax.set_xticks(range(3), DOM, fontsize=8); ax.set_yticks(range(3), DOM, fontsize=8)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(NAME[m] + (" (1 run)" if m == "tfidf_lr" else ""), fontsize=9.5, color=INK, pad=4)
    ax.set_xlabel("Test domain", fontsize=8, color=INK2); ax.set_ylabel("Training domain", fontsize=8, color=INK2)
axes.flat[5].axis("off")
cax = fig.add_axes([0.70, 0.13, 0.22, 0.03])
cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_label("Macro-F1", fontsize=8)
cb.outline.set_visible(False); cax.tick_params(labelsize=7.5)
fig.text(0.70, 0.27, "Boxed, bold cells = in-domain\n(train and test on the same domain).\n"
         "Values: mean ± std over seeds 1–3.", fontsize=7.5, color=INK2, va="top")
fig.tight_layout(h_pad=1.2, w_pad=0.6)
save(fig, "fig1_heatmaps_macro_f1")

# ---------- Fig 2: in-domain vs cross-domain ----------
fig, ax = plt.subplots(figsize=(6.3, 3.0))
x = np.arange(len(MODELS)); w = 0.36
for k, (key, lab, fc, hat) in enumerate([("ind", "In-domain", "#184f95", ""), ("cross", "Cross-domain", "#9ec5f4", "////")]):
    v = S.loc[MODELS, key].values; e = S.loc[MODELS, key + "_std"].values
    b = ax.bar(x + (k - 0.5) * w, v, w * 0.94, color=fc, hatch=hat, edgecolor=INK if hat else fc, lw=0.5, label=lab,
               yerr=np.where(e > 0, e, np.nan), capsize=2, error_kw=dict(lw=0.7, ecolor=INK))
    for xi, vi, ei in zip(x + (k - 0.5) * w, v, e):
        ax.text(xi, vi + ei + 0.012, f"{vi:.3f}", ha="center", fontsize=7, color=INK)
for xi, m in zip(x, MODELS):
    ax.text(xi, 0.885, f"drop {S.loc[m, 'drop_abs']:.3f}\n({S.loc[m, 'drop_rel']:.1f}%)", ha="center", fontsize=7, color=INK2)
ax.set_xticks(x, [NAME[m] for m in MODELS]); ax.set_ylim(0, 0.95); ax.set_ylabel("Macro-F1")
grid(ax); ax.legend(loc="upper right", bbox_to_anchor=(1, 1.16), ncol=2, fontsize=8)
save(fig, "fig2_in_vs_cross_domain")

# ---------- Fig 3: drop per train->test shift ----------
shifts = [(a, b) for a in DOM for b in DOM if a != b]
fig, ax = plt.subplots(figsize=(6.6, 3.3))
x = np.arange(len(shifts)); w = 0.16
for k, m in enumerate(MODELS):
    d = drop[drop.model == m].set_index(["train", "test"]).loc[shifts]
    e = d.drop_abs_std.values
    ax.bar(x + (k - 2) * w, d.drop_abs.values, w * 0.92, color=COL[m], hatch=HAT[m], edgecolor=INK, lw=0.4,
           label=NAME[m], yerr=np.where(e > 0, e, np.nan), capsize=1.5, error_kw=dict(lw=0.6, ecolor=INK))
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(x, [f"{a} →\n{b}" for a, b in shifts]); ax.set_xlabel("Training domain → unseen test domain", fontsize=8)
ax.set_ylabel("Macro-F1 drop\n(in-domain − cross-domain)"); grid(ax)
ax.text(-0.45, 0.285, "Below 0 = higher score on the unseen\ndomain than on the in-domain test set",
        fontsize=7, color=INK2, ha="left", va="top")
ax.set_ylim(-0.12, 0.30)
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=7.5, handlelength=1.6, columnspacing=1.0)
save(fig, "fig3_domain_drop_by_shift")

# ---------- Fig 4: efficiency-performance trade-off ----------
panels = [("train_time_s", "Training time, 8 epochs (s)"), ("peak_gpu_mem_train_mb", "Peak GPU memory, training (MB)"),
          ("latency_ms_mean", "Inference latency, batch 1 (ms)")]
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.7), sharey=True)
base = S.loc["tfidf_lr", "cross"]
for ax, (col, lab) in zip(axes, panels):
    for m in MODELS[:4]:
        xv, xe = E.loc[m, col + "_mean"], E.loc[m, col + "_sd"]
        ax.errorbar(xv, S.loc[m, "cross"], yerr=S.loc[m, "cross_std"], xerr=xe, fmt=MRK[m], ms=7, mfc=COL[m],
                    mec=INK, mew=0.7, ecolor=INK2, elinewidth=0.6, capsize=1.5, label=NAME[m])
        dx = {"banglabert": (6, 4), "xlmr": (-6, 6), "mbert": (-7, 6), "mdistilbert": (6, -9)}[m]
        ax.annotate(NAME[m], (xv, S.loc[m, "cross"]), xytext=dx, textcoords="offset points", fontsize=7,
                    color=INK, ha="right" if dx[0] < 0 else "left")
    ax.axhline(base, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel(lab, fontsize=7.8); grid(ax, "both")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo - 0.08 * (hi - lo), hi + 0.12 * (hi - lo))
axes[0].set_ylabel("Cross-domain Macro-F1"); axes[0].set_ylim(0.46, 0.76)
fig.text(0.5, -0.07, f"Upper-left is better (higher score, lower cost). Dashed line = TF-IDF + LR baseline ({base:.3f}; runs on CPU, so not plotted).\n"
         "Transformers: one Tesla T4, fp16. Error bars: x = std over a model's 9 runs, y = std over seeds.",
         ha="center", fontsize=7, color=INK2)
fig.tight_layout(w_pad=0.8)
save(fig, "fig4_efficiency_tradeoff")

# ---------- Fig 5: per-class F1 ----------
fig, ax = plt.subplots(figsize=(6.3, 3.0))
x = np.arange(3); w = 0.16
for k, m in enumerate(MODELS):
    v = [S.loc[m, f"f1_{c}_all"] for c in CLS]; e = np.array([S.loc[m, f"f1_{c}_all_std"] for c in CLS])
    ax.bar(x + (k - 2) * w, v, w * 0.92, color=COL[m], hatch=HAT[m], edgecolor=INK, lw=0.4, label=NAME[m],
           yerr=np.where(e > 0, e, np.nan), capsize=1.5, error_kw=dict(lw=0.6, ecolor=INK))
ax.set_xticks(x, CLS); ax.set_ylabel("F1 (mean over 9 cells)"); ax.set_ylim(0, 0.95); grid(ax)
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=7.5, handlelength=1.6, columnspacing=1.0)
save(fig, "fig5_per_class_f1")

# ---------- Fig 0 (dataset chapter): class distribution per domain ----------
d = pd.read_csv(CSV, dtype=str, keep_default_na=False)
c = d.groupby(["domain", "label"]).size().unstack().loc[DOM, CLS]
fig, ax = plt.subplots(figsize=(6.0, 2.7))
x = np.arange(3); w = 0.26
for k, (cl, fc, hat) in enumerate(zip(CLS, ["#184f95", "#c3c2b7", "#6da7ec"], ["", "...", "////"])):
    ax.bar(x + (k - 1) * w, c[cl].values, w * 0.92, color=fc, hatch=hat, edgecolor=INK, lw=0.4, label=cl)
    for xi, v in zip(x + (k - 1) * w, c[cl].values):
        ax.text(xi, v + 15, f"{v:,}", ha="center", fontsize=7, color=INK)
ax.set_xticks(x, [f"{dm}\n(n = {c.loc[dm].sum():,})" for dm in DOM]); ax.set_ylabel("Comments"); grid(ax)
ax.legend(ncol=3, loc="upper right", fontsize=8)
save(fig, "fig0_class_distribution")
print("figures written:", sorted(os.listdir(F)))
