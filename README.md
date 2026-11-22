# Cross-Domain Robustness and Efficiency of Transformers for Bangla Sentiment Analysis

**A Systematic Evaluation of Cross-Domain Robustness and Efficiency–Performance Trade-offs of Monolingual and Multilingual Transformer Models for Bangla Sentiment Analysis**

Final-Year Design Project (FYDP), Department of Computer Science and Engineering, Daffodil International University, 2026.

- **Authors:** Roshaed Al Fardin, Khandokar Mortaja Nijul
- **Supervisor:** Raja Tariqul Hasan Tusher (Assistant Professor, CSE, DIU)
- **Co-supervisor:** Faiza Feroz (Lecturer, CSE, DIU)
- **Status:** FYDP report, November 2026. A research paper is in preparation.

## What the study does

- **Data:** 6,073 Bangla comments from three domains (**News**, **Review**, **Social**), labelled Negative / Neutral / Positive. See [`data/README.md`](data/README.md).
- **Models:** BanglaBERT (monolingual), mBERT, XLM-R base and multilingual DistilBERT (multilingual), plus a TF-IDF + Logistic Regression baseline.
- **Cross-domain test:** each model is fine-tuned on one domain and tested on all three test sets, which gives a 3×3 train → test matrix.
- **Scale:** 36 fine-tuning runs (4 models × 3 training domains × 3 seeds), each evaluated on all three test sets (108 evaluations).
- **Efficiency:** training time, peak GPU memory, latency, throughput and model size, all measured on one Tesla T4.
- **Fair protocol:** identical hyperparameters for every model, fixed seeds (1, 2, 3), fixed splits, class-weighted loss and model selection on validation Macro-F1 only.

## Main results

Macro-F1 is averaged over seeds. In-domain is the mean of the 3 diagonal cells, and cross-domain is the mean of the 6 off-diagonal cells. Drop = in-domain minus cross-domain, per training domain.

| Model | Params | In-domain | Cross-domain | Avg. drop | Train time (8 epochs) | Peak train memory | Latency (batch 1) |
|---|---|---|---|---|---|---|---|
| BanglaBERT | 110.6 M | **0.761** | **0.719** | **0.042** (5.1%) | 73.8 s | 2,747 MB | 12.9 ms |
| XLM-R base | 278.0 M | 0.695 | 0.639 | 0.056 (7.3%) | 140.1 s | 5,379 MB | 12.7 ms |
| mBERT | 177.9 M | 0.617 | 0.532 | 0.085 (12.3%) | 112.9 s | 3,788 MB | 12.6 ms |
| mDistilBERT | 135.3 M | 0.580 | 0.497 | 0.083 (11.5%) | 72.5 s | 2,631 MB | **6.7 ms** |
| TF-IDF + LR | ~0.1 M | 0.612 | 0.521 | 0.091 (13.4%) | 1.7 s (CPU) | – | 2.9 ms (CPU) |

- BanglaBERT is the best model in all 9 train → test cells and loses the least under domain shift. It also has the fewest parameters of the four transformers.
- mBERT and multilingual DistilBERT score below the TF-IDF baseline in 4 and 7 of the 9 cells.
- The Review test set seems easier than the others. Models trained on News or Social often score higher on Review than on their own test set, so some "drops" are negative. Read the full matrix below, not only the averages.

![3×3 Macro-F1 heatmaps](outputs/figures/fig1_heatmaps_macro_f1.png)

**Limitation:** all models share one set of hyperparameters (lr 2e-5, 8 epochs, batch 16), with no per-model tuning. The multilingual models may be somewhat under-trained: their best epoch was often 6–8 of 8. Per-model tuning is planned before the paper.

## Repository layout

```
notebooks/fydp_phase1_experiments.ipynb   Kaggle notebook: data checks, baseline, all 36 runs
analysis/verify.py        recomputes every stored score from the saved predictions
analysis/analyse.py       rebuilds all summary tables from the raw run files
analysis/figures.py       report figures (PNG 300 dpi + PDF)
analysis/tables.py        report tables (tables.json, tables.md)
analysis/tables_docx.js   puts the tables and figures into one Word file (Node.js)
results/all-v1/           raw Kaggle output: 39 run files (36 transformer + 3 baseline) + summary CSVs
outputs/                  tables and figures built from results/all-v1
data/README.md            dataset format (the CSV itself is not in this repository)
```

Every run file in `results/all-v1/runs/` stores the settings, the training history, all test metrics, the efficiency numbers and every test prediction (comment id → predicted label). No comment text is stored there.

## How to reproduce

### 1. Experiments (Kaggle, free GPU)

1. Upload `bangla_sentiment_splits.csv` to Kaggle as a **private** dataset.
2. Import `notebooks/fydp_phase1_experiments.ipynb` into Kaggle.
3. Settings: **Accelerator → GPU T4 x2** (the notebook uses one T4) and **Internet → On**. Then add the dataset with **Add Input**.
4. Keep `RUN_PLAN = "all"` and click **Save Version → Save & Run All**. All 36 runs took about 67 minutes on one T4.
5. Download `fydp_results.zip` from the version's **Output** tab.

The notebook stops before training if the data is not the frozen version, which it checks with the content fingerprint `51198b5c…`.

### 2. Analysis (any computer, CPU only)

```bash
pip install -r requirements.txt
CSV=data/bangla_sentiment_splits.csv          # your local copy (git ignores it)

python analysis/verify.py  results/all-v1 $CSV           # recompute all 117 evaluations
python analysis/analyse.py results/all-v1 $CSV outputs   # summary tables -> outputs/tables/
python analysis/figures.py outputs $CSV                  # figures -> outputs/figures/
python analysis/tables.py  outputs $CSV                  # report tables -> outputs/tables.md

# optional: tables + figures in one Word file
cd analysis && npm install && node tables_docx.js ../outputs
```

Running these commands rebuilds the tables and PNG figures in `outputs/` exactly as they are in this repository.

### Software versions

- **Experiments (Kaggle):** Python 3.13.16, PyTorch 2.11.0 (CUDA 13.0), Transformers 5.20.2, scikit-learn 1.6.1, Tesla T4, plus the [BanglaBERT normalizer](https://github.com/csebuetnlp/normalizer). These are recorded in `results/all-v1/session_info.json` and in every run file.
- **Analysis:** see `requirements.txt`.

## Data and labelling

The dataset is **not** in this repository. It stays out until the terms of use of the source platforms have been reviewed. Of the labels, 47.2% were made by a human annotator and 52.8% by an AI model (Claude, Anthropic), which followed the same annotation guidelines. Every row records where its label came from, and all results are also reported separately for human- and AI-labelled test comments. Details are in [`data/README.md`](data/README.md).

## AI assistance

The experiment and analysis code was developed with the help of an AI assistant (Claude, Anthropic), which also produced 52.8% of the dataset labels. The FYDP report states this as well.

## Citation

A paper is in preparation. Until then, cite the FYDP report:

> Roshaed Al Fardin and Khandokar Mortaja Nijul, "A Systematic Evaluation of Cross-Domain Robustness and Efficiency–Performance Trade-offs of Monolingual and Multilingual Transformer Models for Bangla Sentiment Analysis," Final-Year Design Project report, Department of CSE, Daffodil International University, 2026.

## License

The code and result files in this repository are released under the [MIT License](LICENSE). The license does not cover the dataset, which is not part of this repository.
