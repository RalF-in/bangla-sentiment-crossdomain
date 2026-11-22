"""Phase 2, step 1b: rebuild every report number from the 39 raw run JSONs.

Usage: python3 -I analyse.py <results_dir> <dataset_csv> <out_dir>
Writes tidy CSVs into <out_dir>/tables/ and prints checks.
All aggregation rules are written out here so the report can describe them exactly.
"""
import json, glob, sys, os
import numpy as np, pandas as pd

RES, CSV, OUT = sys.argv[1:4]
os.makedirs(f"{OUT}/tables", exist_ok=True)
DOM = ["News", "Review", "Social"]
MODELS = ["banglabert", "xlmr", "mbert", "mdistilbert", "tfidf_lr"]
NAME = {"banglabert": "BanglaBERT", "xlmr": "XLM-R", "mbert": "mBERT",
        "mdistilbert": "mDistilBERT", "tfidf_lr": "TF-IDF + LR"}
CLS = ["Negative", "Neutral", "Positive"]

runs = [json.load(open(f)) for f in sorted(glob.glob(f"{RES}/runs/*.json"))]

# ---- long table: one row per (model, train, seed, test, group) ----
rows = []
for r in runs:
    for te in DOM:
        for g in ["all", "Human", "AI"]:
            m = r["test"][te][g]
            rows.append(dict(model=r["model"], train=r["train_domain"], seed=r["seed"], test=te, group=g,
                             n=m["n"], acc=m["accuracy"], mf1=m["macro_f1"], wf1=m["weighted_f1"],
                             mp=m["macro_precision"], mr=m["macro_recall"],
                             f1_Negative=m["f1_Negative"], f1_Neutral=m["f1_Neutral"], f1_Positive=m["f1_Positive"]))
L = pd.DataFrame(rows)
L["in_domain"] = L.train == L.test
A = L[L.group == "all"]

def sd(x):  # sample std over seeds (ddof=1); NaN-safe for the single-run baseline
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0

# ---- 3x3 matrix (mean, std over seeds) ----
mat = A.groupby(["model", "train", "test"]).mf1.agg(["mean", sd, "count"]).reset_index()
mat.columns = ["model", "train", "test", "mean", "std", "n_seeds"]
mat.to_csv(f"{OUT}/tables/matrix_macro_f1_tidy.csv", index=False)

# check against Kaggle's matrix CSV
kag = pd.read_csv(f"{RES}/matrix_macro_f1.csv")
md = 0
for _, k in kag.iterrows():
    for te in DOM:
        v = str(k[te]).split(" ± ")
        row = mat[(mat.model == k.model) & (mat.train == k.train) & (mat.test == te)].iloc[0]
        md = max(md, abs(float(v[0]) - round(row["mean"], 4)))
        if len(v) > 1: md = max(md, abs(float(v[1]) - round(row["std"], 4)))
print("max diff vs Kaggle matrix_macro_f1.csv:", md)

# ---- best model per cell ----
best = mat.loc[mat.groupby(["train", "test"])["mean"].idxmax()]
print("best model per cell:", best.model.value_counts().to_dict())
mb = mat.pivot_table(index=["train", "test"], columns="model", values="mean")
print("cells where mBERT < TF-IDF:", int((mb.mbert < mb.tfidf_lr).sum()),
      "| mDistilBERT < TF-IDF:", int((mb.mdistilbert < mb.tfidf_lr).sum()),
      "| XLM-R < TF-IDF:", int((mb.xlmr < mb.tfidf_lr).sum()))

# ---- domain drop per (model, train, test, seed): in-domain(train) - cross(train->test) ----
ind = A[A.in_domain].set_index(["model", "train", "seed"]).mf1
cr = A[~A.in_domain].copy()
cr["drop_abs"] = cr.apply(lambda x: ind[(x.model, x.train, x.seed)] - x.mf1, axis=1)
cr["drop_rel"] = cr.apply(lambda x: 100 * x.drop_abs / ind[(x.model, x.train, x.seed)], axis=1)
drop = cr.groupby(["model", "train", "test"]).agg(drop_abs=("drop_abs", "mean"), drop_abs_std=("drop_abs", sd),
                                                  drop_rel=("drop_rel", "mean"), drop_rel_std=("drop_rel", sd)).reset_index()
drop.to_csv(f"{OUT}/tables/domain_drop_tidy.csv", index=False)
print("negative mean drops (model, train->test):",
      [(r.model, f"{r.train}->{r.test}", round(r.drop_abs, 4)) for r in drop.itertuples() if r.drop_abs < 0])

# ---- per-model summary; std = std over seeds of the per-seed average (so it reflects seed variation) ----
summ = []
for m in MODELS:
    a = A[A.model == m]
    per_seed = a.groupby("seed").apply(lambda s: pd.Series(dict(
        ind=s[s.in_domain].mf1.mean(), cross=s[~s.in_domain].mf1.mean(),
        ind_acc=s[s.in_domain].acc.mean(), cross_acc=s[~s.in_domain].acc.mean(),
        ind_wf1=s[s.in_domain].wf1.mean(), cross_wf1=s[~s.in_domain].wf1.mean())), include_groups=False)
    c = cr[cr.model == m].groupby("seed")
    ds = c.drop_abs.mean(); dr = c.drop_rel.mean()
    row = dict(model=m)
    for k in per_seed.columns:
        row[k] = per_seed[k].mean(); row[k + "_std"] = sd(per_seed[k])
    row.update(drop_abs=ds.mean(), drop_abs_std=sd(ds), drop_rel=dr.mean(), drop_rel_std=sd(dr))
    for cl in CLS:
        row[f"f1_{cl}_all"] = a[f"f1_{cl}"].mean()
        row[f"f1_{cl}_in"] = a[a.in_domain][f"f1_{cl}"].mean()
        row[f"f1_{cl}_cross"] = a[~a.in_domain][f"f1_{cl}"].mean()
        row[f"f1_{cl}_all_std"] = sd(a.groupby("seed")[f"f1_{cl}"].mean())
    summ.append(row)
S = pd.DataFrame(summ); S.to_csv(f"{OUT}/tables/summary_by_model.csv", index=False)
kd = pd.read_csv(f"{RES}/domain_drop_avg_by_model.csv")
for _, k in kd.iterrows():
    v = [float(x) for x in str(k.drop_abs).split(" ± ")]
    s = S[S.model == k.model].iloc[0]
    print(f"drop check {k.model}: kaggle {v} | mine {s.drop_abs:.4f} ± {s.drop_abs_std:.4f}")
print("weakest class per model:", {r.model: min(CLS, key=lambda c: r[f"f1_{c}_all"]) for _, r in S.iterrows()})

# ---- efficiency: mean, std over a model's runs ----
eff = []
for r in runs:
    e = r["efficiency"]; eff.append(dict(model=r["model"], device=e["device"], **{k: e.get(k, np.nan) for k in
        ["train_time_s", "fit_time_with_val_s", "peak_gpu_mem_train_mb", "peak_gpu_mem_infer_mb",
         "latency_ms_mean", "latency_ms_p50", "throughput_per_s", "n_params", "model_size_mb"]}))
E = pd.DataFrame(eff)
Eg = E.drop(columns="device").groupby("model").agg(["mean", sd, "count"]); Eg.columns = ["_".join(c) for c in Eg.columns]
Eg = Eg.reset_index(); Eg.to_csv(f"{OUT}/tables/efficiency_tidy.csv", index=False)
print("efficiency run counts:", dict(zip(Eg.model, Eg.train_time_s_count)), "| devices:", E.groupby("model").device.unique().to_dict())

# ---- human vs AI: mean over cells and seeds; std over seeds of per-seed average ----
hv = []
for m in MODELS:
    x = L[(L.model == m) & (L.group != "all")]
    row = dict(model=m)
    for scope, msk in [("in", x.in_domain), ("cross", ~x.in_domain)]:
        for g in ["Human", "AI"]:
            y = x[msk & (x.group == g)]
            ps = y.groupby("seed").mf1.mean()
            row[f"{scope}_{g}"] = ps.mean(); row[f"{scope}_{g}_std"] = sd(ps)
    hv.append(row)
H = pd.DataFrame(hv); H.to_csv(f"{OUT}/tables/human_vs_ai_summary.csv", index=False)
# test-row counts per domain and label source
d = pd.read_csv(CSV, dtype=str, keep_default_na=False)
cnt = d[d.split == "test"].groupby(["domain", "label_source"]).size().unstack(fill_value=0)
cnt.to_csv(f"{OUT}/tables/test_counts_by_source.csv"); print("test rows by source:\n", cnt)
print("overall AI share:", round(100 * (d.label_source == "AI").mean(), 1), "% | by domain:",
      (100 * d.groupby("domain").label_source.apply(lambda s: (s == "AI").mean())).round(1).to_dict())
print("label counts by domain:\n", d.groupby(["domain", "label"]).size().unstack())
print("split sizes:\n", d.groupby(["domain", "split"]).size().unstack())

# ---- training dynamics (for limitations) ----
be = pd.DataFrame([dict(model=r["model"], train=r["train_domain"], seed=r["seed"], best_epoch=r["best_epoch"],
                        last_gain=r["history"][-1]["val_macro_f1"] - r["history"][-2]["val_macro_f1"])
                   for r in runs if r["model"] != "tfidf_lr"])
be.to_csv(f"{OUT}/tables/best_epochs.csv", index=False)
multi = be[be.model != "banglabert"]
print("multilingual runs with best epoch 6-8:", int((multi.best_epoch >= 6).sum()), "of", len(multi))
print("best epoch by model:", be.groupby("model").best_epoch.apply(list).to_dict())
print("baseline chosen C:", {r["train_domain"]: r["chosen_C"] for r in runs if r["model"] == "tfidf_lr"})
L.to_csv(f"{OUT}/tables/results_long_rebuilt.csv", index=False)
