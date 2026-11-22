"""Step 1: verify the all-v1 results and rebuild every summary from the raw run JSONs."""
import json, glob, hashlib, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score

RES, CSV = sys.argv[1], sys.argv[2]
FP = "51198b5c9318807a81aec9a65e81de23"
LABELS = ["Negative", "Neutral", "Positive"]

df = pd.read_csv(CSV, dtype=str, keep_default_na=False)
s = df.sort_values("id")
cols = ["id", "text", "label", "domain", "split", "label_source"]
fp = hashlib.md5("\n".join("\t".join(r) for r in s[cols].values).encode("utf-8")).hexdigest()
print("rows", len(df), "| recomputed fingerprint", fp, "| match", fp == FP)
test = df[df.split == "test"].set_index("id")
print("test sizes", test.domain.value_counts().to_dict())

runs = [json.load(open(f)) for f in sorted(glob.glob(f"{RES}/runs/*.json"))]
tr = [r for r in runs if r["model"] != "tfidf_lr"]; bl = [r for r in runs if r["model"] == "tfidf_lr"]
print("transformer runs", len(tr), "| baseline runs", len(bl))
combos = {(r["model"], r["train_domain"], r["seed"]) for r in tr}
print("unique model/domain/seed combos", len(combos))
print("GPUs", {r["env"]["gpu"] for r in runs}, "| eff devices", {r["efficiency"]["device"] for r in runs})
print("fingerprints", {r["data_fingerprint"] for r in runs})
print("settings hashes (transformers)", {r["settings_hash"] for r in tr}, "| epochs", {r["hp"]["epochs"] for r in tr})
print("collapsed any", any(r.get("collapsed") for r in tr))
print("best epochs", sorted(r["best_epoch"] for r in tr))

# recompute every test metric from saved predictions against the CSV labels
maxdiff = 0; n_eval = 0
for r in runs:
    for dom, p in r["predictions"].items():
        y = test.loc[p["id"], "label"].map(LABELS.index).values
        pred = np.array(p["pred"])
        assert (test.loc[p["id"], "domain"] == dom).all() and len(p["id"]) == (test.domain == dom).sum()
        for grp in ["all", "Human", "AI"]:
            m = np.ones(len(y), bool) if grp == "all" else (test.loc[p["id"], "label_source"].values == grp)
            if grp != "all" and n_eval == 0: print("label_source values", set(test.label_source))
            mf = f1_score(y[m], pred[m], average="macro", labels=[0, 1, 2], zero_division=0)
            maxdiff = max(maxdiff, abs(mf - r["test"][dom][grp]["macro_f1"]))
        n_eval += 1
print("evaluations (run x test set)", n_eval, "| max |recomputed - stored| macro-F1", maxdiff)
