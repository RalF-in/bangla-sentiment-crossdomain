"""Phase 2, step 3: report tables -> tables.json (rendered to .docx by tables_docx.js) + tables.md (for the log).

Usage: python3 -I tables.py <out_dir> <dataset_csv>
Every number comes from out/tables/*.csv (built by analyse.py from the raw run JSONs) or the dataset CSV.
"""
import sys, json
import pandas as pd

OUT, CSV = sys.argv[1:3]; T = f"{OUT}/tables"
DOM = ["News", "Review", "Social"]; CLS = ["Negative", "Neutral", "Positive"]
MODELS = ["banglabert", "xlmr", "mbert", "mdistilbert", "tfidf_lr"]
NAME = {"banglabert": "BanglaBERT", "xlmr": "XLM-R", "mbert": "mBERT", "mdistilbert": "mDistilBERT", "tfidf_lr": "TF-IDF + LR"}
mat = pd.read_csv(f"{T}/matrix_macro_f1_tidy.csv"); S = pd.read_csv(f"{T}/summary_by_model.csv").set_index("model")
drop = pd.read_csv(f"{T}/domain_drop_tidy.csv"); E = pd.read_csv(f"{T}/efficiency_tidy.csv").set_index("model")
H = pd.read_csv(f"{T}/human_vs_ai_summary.csv").set_index("model")
d = pd.read_csv(CSV, dtype=str, keep_default_na=False)

def pm(m, s, k=3, base=False):
    return f"{m:.{k}f}" if base else f"{m:.{k}f} ± {s:.{k}f}"

tables = []
def add(num, title, header, rows, notes, bold=None, widths=None):
    tables.append(dict(num=num, title=title, header=header, rows=rows, notes=notes, bold=bold or [], widths=widths))

# ---- 3.1 dataset ----
rows = []
for dm in DOM + ["Total"]:
    x = d if dm == "Total" else d[d.domain == dm]
    c = x.label.value_counts()
    rows.append([dm, f"{len(x):,}"] + [f"{c.get(k, 0):,} ({100 * c.get(k, 0) / len(x):.1f}%)" for k in CLS]
                + [f"{100 * (x.label_source == 'AI').mean():.1f}%"])
add("3.1", "Final dataset: comments and class distribution per domain",
    ["Domain", "Comments", "Negative", "Neutral", "Positive", "AI-labelled"], rows,
    "After deduplication (26 exact and 5 near-duplicate copies removed). AI-labelled = share of labels assigned by Claude (Anthropic); the rest were labelled by human annotators.",
    bold=[(3, i) for i in range(6)])

# ---- 3.2 splits ----
rows = []
for dm in DOM + ["Total"]:
    x = d if dm == "Total" else d[d.domain == dm]
    sp = x.split.value_counts(); te = x[x.split == "test"].label_source.value_counts()
    rows.append([dm] + [f"{sp.get(k, 0):,}" for k in ["train", "val", "test"]] + [str(te.get("Human", 0)), str(te.get("AI", 0))])
add("3.2", "Fixed train / validation / test splits and test-set label origin",
    ["Domain", "Train", "Validation", "Test", "Test: Human-labelled", "Test: AI-labelled"], rows,
    "80/10/10 split per domain, stratified by label × label source, seed 42. Created once and shared by every model.",
    bold=[(3, i) for i in range(6)])

# ---- 3.3 hyperparameters ----
add("3.3", "Shared fine-tuning settings (identical for all four transformers)", ["Setting", "Value"], [
    ["Maximum sequence length", "128 tokens"], ["Batch size", "16"], ["Optimiser", "AdamW, learning rate 2 × 10⁻⁵, weight decay 0.01 (not on bias/LayerNorm)"],
    ["Schedule", "Linear decay with 10% warm-up; gradient clipping at 1.0"], ["Epochs", "8; the epoch with the best validation Macro-F1 is kept"],
    ["Loss", "Class-weighted cross-entropy, weight = n / (3 × class count) on the training domain"],
    ["Precision", "fp16 mixed precision"], ["Seeds", "1, 2, 3 (Python, NumPy, PyTorch, data order; cuDNN deterministic)"],
    ["Hardware", "One NVIDIA Tesla T4 (Kaggle)"], ["Per-model tuning", "None (shared settings; see Limitations)"]],
    "TF-IDF + LR baseline: word 1–2-grams + character 2–5-grams, sublinear TF, class_weight = balanced; C chosen from {0.1, 1, 10} on validation Macro-F1 (News 10, Review 0.1, Social 1).",
    widths=[2600, 6400])

# ---- 4.1 full matrix ----
rows, bold = [], []
for m in MODELS:
    for i, tr in enumerate(DOM):
        r = [NAME[m] if i == 0 else "", tr]
        for te in DOM:
            x = mat[(mat.model == m) & (mat.train == tr) & (mat.test == te)].iloc[0]
            r.append(pm(x["mean"], x["std"], 3, m == "tfidf_lr"))
            best = mat[(mat.train == tr) & (mat.test == te)].sort_values("mean").iloc[-1].model
            if best == m: bold.append((len(rows), 2 + DOM.index(te)))
        rows.append(r)
add("4.1", "Macro-F1 for every training domain (rows) and test domain (columns)",
    ["Model", "Train \\ Test", "News", "Review", "Social"], rows,
    "Mean ± standard deviation over seeds 1–3 (TF-IDF + LR is deterministic: one run). In-domain cells: Train = Test. Bold = best model in that cell (BanglaBERT in all 9 cells). 36 fine-tuning runs (4 models × 3 training domains × 3 seeds), each evaluated on all three test sets (108 evaluations).",
    bold=bold, widths=[1800, 1400, 1950, 1950, 1950])

# ---- 4.2 summary ----
rows = []
for m in MODELS:
    s = S.loc[m]; b = m == "tfidf_lr"
    rows.append([NAME[m], pm(s.ind, s.ind_std, 3, b), pm(s.cross, s.cross_std, 3, b), pm(s.ind_acc, s.ind_acc_std, 3, b),
                 pm(s.cross_acc, s.cross_acc_std, 3, b), pm(s.drop_abs, s.drop_abs_std, 3, b), pm(s.drop_rel, s.drop_rel_std, 1, b) + "%"])
add("4.2", "Per-model summary: in-domain vs cross-domain performance",
    ["Model", "In-domain Macro-F1", "Cross-domain Macro-F1", "In-domain Acc.", "Cross-domain Acc.", "Avg. drop (abs.)", "Avg. drop (rel.)"], rows,
    "In-domain = mean of the 3 diagonal cells; cross-domain = mean of the 6 off-diagonal cells. Drop = in-domain Macro-F1 of the training domain − cross-domain Macro-F1, averaged over the 6 shifts; relative drop = drop / in-domain × 100. ± = standard deviation over seeds of the per-seed average.",
    bold=[(0, i) for i in range(7)])

# ---- 4.3 drop per shift ----
shifts = [(a, b) for a in DOM for b in DOM if a != b]
rows = []
for a, b_ in shifts:
    r = [f"{a} → {b_}"]
    for m in MODELS:
        x = drop[(drop.model == m) & (drop.train == a) & (drop.test == b_)].iloc[0]
        r.append(f"{x.drop_abs:+.3f}".replace("-", "−") + ("" if m == "tfidf_lr" else f" ± {x.drop_abs_std:.3f}"))
    rows.append(r)
add("4.3", "Macro-F1 drop for each domain shift (in-domain − cross-domain)",
    ["Shift (train → test)"] + [NAME[m] for m in MODELS], rows,
    "Negative values mean the model scored higher on the unseen test domain than on its own in-domain test set. All 8 negative mean values involve the Review test set, which appears easier than the News and Social test sets; the drop therefore mixes domain shift with test-set difficulty. Mean ± std over seeds.",
    widths=[1700, 1500, 1500, 1500, 1500, 1350])

# ---- 4.4 per-class ----
rows = []
for m in MODELS:
    s = S.loc[m]
    rows.append([NAME[m]] + [f"{s[f'f1_{c}_in']:.3f} / {s[f'f1_{c}_cross']:.3f}" for c in CLS] + [f"{s['f1_Neutral_all']:.3f}"])
add("4.4", "Per-class F1, in-domain / cross-domain",
    ["Model", "Negative", "Neutral", "Positive", "Neutral (all 9 cells)"], rows,
    "Each cell: mean F1 over the 3 in-domain cells / over the 6 cross-domain cells (and over seeds). Neutral is the weakest class for every model.")

# ---- 4.5 efficiency ----
rows = []
for m in MODELS:
    e = E.loc[m]; b = m == "tfidf_lr"
    rows.append([NAME[m], f"{e.n_params_mean / 1e6:.1f} M" if not b else f"{e.n_params_mean / 1e3:.0f} k",
                 f"{e.model_size_mb_mean:,.0f} MB" if not b else f"{e.model_size_mb_mean:.1f} MB",
                 f"{e.train_time_s_mean:.1f} ± {e.train_time_s_sd:.1f}" + (" (CPU)" if b else ""),
                 "–" if b else f"{e.peak_gpu_mem_train_mb_mean:,.0f}", "–" if b else f"{e.peak_gpu_mem_infer_mb_mean:,.0f}",
                 f"{e.latency_ms_mean_mean:.1f} ± {e.latency_ms_mean_sd:.1f}" + (" (CPU)" if b else ""),
                 f"{e.throughput_per_s_mean:,.0f} ± {e.throughput_per_s_sd:,.0f}" + (" (CPU)" if b else "")])
add("4.5", "Computational efficiency (one Tesla T4, fp16; baseline on CPU)",
    ["Model", "Params", "Size (fp32)", "Train time (s)", "Peak GPU mem. train (MB)", "Peak GPU mem. infer (MB)", "Latency bs 1 (ms)", "Throughput bs 64 (comments/s)"], rows,
    "Mean ± std over each model's 9 runs (baseline: 3 runs). Train time = 8 epochs of training steps only. Latency = mean ms per comment at batch size 1 over 200 in-domain test comments after 10 warm-up passes. Throughput at batch 64, tokenisation excluded. Baseline parameters = number of LR coefficients (vocabulary size varies by training domain); size = pickled model. CPU and GPU timings are not directly comparable.",
    widths=[1350, 900, 1000, 1150, 1150, 1150, 1100, 1250])

# ---- 4.6 human vs AI ----
rows = []
for m in MODELS:
    h = H.loc[m]; b = m == "tfidf_lr"
    rows.append([NAME[m]] + [pm(h[k], h[k + "_std"], 3, b) for k in ["in_Human", "in_AI", "cross_Human", "cross_AI"]])
cnt = d[d.split == "test"].label_source.value_counts()
add("4.6", "Macro-F1 on Human-labelled vs AI-labelled test rows",
    ["Model", "In-domain: Human", "In-domain: AI", "Cross-domain: Human", "Cross-domain: AI"], rows,
    f"Test rows: {cnt['Human']} Human-labelled, {cnt['AI']} AI-labelled (per domain in Table 3.2). Mean over cells, ± std over seeds. Descriptive only; no significance test. Subsets are small (59 Human rows in the News test set), so differences of a few points should not be over-interpreted.")

json.dump(tables, open(f"{OUT}/tables.json", "w"), ensure_ascii=False, indent=1)
with open(f"{OUT}/tables.md", "w") as f:
    for t in tables:
        f.write(f"**Table {t['num']}: {t['title']}**\n\n| " + " | ".join(t["header"]) + " |\n|" + "---|" * len(t["header"]) + "\n")
        for r in t["rows"]: f.write("| " + " | ".join(r) + " |\n")
        f.write(f"\n_{t['notes']}_\n\n")
print(open(f"{OUT}/tables.md").read())
