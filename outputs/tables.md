**Table 3.1: Final dataset: comments and class distribution per domain**

| Domain | Comments | Negative | Neutral | Positive | AI-labelled |
|---|---|---|---|---|---|
| News | 2,066 | 1,276 (61.8%) | 412 (19.9%) | 378 (18.3%) | 71.2% |
| Review | 1,984 | 583 (29.4%) | 684 (34.5%) | 717 (36.1%) | 32.8% |
| Social | 2,023 | 744 (36.8%) | 568 (28.1%) | 711 (35.1%) | 53.5% |
| Total | 6,073 | 2,603 (42.9%) | 1,664 (27.4%) | 1,806 (29.7%) | 52.8% |

_After deduplication (26 exact and 5 near-duplicate copies removed). AI-labelled = share of labels assigned by Claude (Anthropic); the rest were labelled by human annotators._

**Table 3.2: Fixed train / validation / test splits and test-set label origin**

| Domain | Train | Validation | Test | Test: Human-labelled | Test: AI-labelled |
|---|---|---|---|---|---|
| News | 1,652 | 207 | 207 | 59 | 148 |
| Review | 1,587 | 198 | 199 | 134 | 65 |
| Social | 1,618 | 202 | 203 | 94 | 109 |
| Total | 4,857 | 607 | 609 | 287 | 322 |

_80/10/10 split per domain, stratified by label × label source, seed 42. Created once and shared by every model._

**Table 3.3: Shared fine-tuning settings (identical for all four transformers)**

| Setting | Value |
|---|---|
| Maximum sequence length | 128 tokens |
| Batch size | 16 |
| Optimiser | AdamW, learning rate 2 × 10⁻⁵, weight decay 0.01 (not on bias/LayerNorm) |
| Schedule | Linear decay with 10% warm-up; gradient clipping at 1.0 |
| Epochs | 8; the epoch with the best validation Macro-F1 is kept |
| Loss | Class-weighted cross-entropy, weight = n / (3 × class count) on the training domain |
| Precision | fp16 mixed precision |
| Seeds | 1, 2, 3 (Python, NumPy, PyTorch, data order; cuDNN deterministic) |
| Hardware | One NVIDIA Tesla T4 (Kaggle) |
| Per-model tuning | None (shared settings; see Limitations) |

_TF-IDF + LR baseline: word 1–2-grams + character 2–5-grams, sublinear TF, class_weight = balanced; C chosen from {0.1, 1, 10} on validation Macro-F1 (News 10, Review 0.1, Social 1)._

**Table 4.1: Macro-F1 for every training domain (rows) and test domain (columns)**

| Model | Train \ Test | News | Review | Social |
|---|---|---|---|---|
| BanglaBERT | News | 0.718 ± 0.007 | 0.749 ± 0.015 | 0.700 ± 0.023 |
|  | Review | 0.693 ± 0.035 | 0.819 ± 0.006 | 0.713 ± 0.018 |
|  | Social | 0.705 ± 0.022 | 0.753 ± 0.032 | 0.745 ± 0.011 |
| XLM-R | News | 0.664 ± 0.019 | 0.673 ± 0.020 | 0.621 ± 0.017 |
|  | Review | 0.613 ± 0.014 | 0.769 ± 0.021 | 0.593 ± 0.021 |
|  | Social | 0.631 ± 0.037 | 0.700 ± 0.035 | 0.652 ± 0.010 |
| mBERT | News | 0.544 ± 0.009 | 0.557 ± 0.027 | 0.496 ± 0.051 |
|  | Review | 0.484 ± 0.032 | 0.716 ± 0.020 | 0.516 ± 0.042 |
|  | Social | 0.489 ± 0.033 | 0.653 ± 0.024 | 0.592 ± 0.001 |
| mDistilBERT | News | 0.488 ± 0.027 | 0.559 ± 0.001 | 0.480 ± 0.028 |
|  | Review | 0.463 ± 0.013 | 0.704 ± 0.007 | 0.468 ± 0.021 |
|  | Social | 0.467 ± 0.024 | 0.545 ± 0.028 | 0.546 ± 0.017 |
| TF-IDF + LR | News | 0.548 | 0.514 | 0.442 |
|  | Review | 0.508 | 0.720 | 0.489 |
|  | Social | 0.560 | 0.612 | 0.568 |

_Mean ± standard deviation over seeds 1–3 (TF-IDF + LR is deterministic: one run). In-domain cells: Train = Test. Bold = best model in that cell (BanglaBERT in all 9 cells). 36 fine-tuning runs (4 models × 3 training domains × 3 seeds), each evaluated on all three test sets (108 evaluations)._

**Table 4.2: Per-model summary: in-domain vs cross-domain performance**

| Model | In-domain Macro-F1 | Cross-domain Macro-F1 | In-domain Acc. | Cross-domain Acc. | Avg. drop (abs.) | Avg. drop (rel.) |
|---|---|---|---|---|---|---|
| BanglaBERT | 0.761 ± 0.005 | 0.719 ± 0.013 | 0.782 ± 0.003 | 0.739 ± 0.019 | 0.042 ± 0.017 | 5.1 ± 2.2% |
| XLM-R | 0.695 ± 0.010 | 0.639 ± 0.013 | 0.717 ± 0.010 | 0.666 ± 0.014 | 0.056 ± 0.017 | 7.3 ± 2.6% |
| mBERT | 0.617 ± 0.009 | 0.532 ± 0.022 | 0.646 ± 0.010 | 0.558 ± 0.011 | 0.085 ± 0.029 | 12.3 ± 4.2% |
| mDistilBERT | 0.580 ± 0.012 | 0.497 ± 0.007 | 0.605 ± 0.015 | 0.534 ± 0.004 | 0.083 ± 0.018 | 11.5 ± 3.2% |
| TF-IDF + LR | 0.612 | 0.521 | 0.649 | 0.544 | 0.091 | 13.4% |

_In-domain = mean of the 3 diagonal cells; cross-domain = mean of the 6 off-diagonal cells. Drop = in-domain Macro-F1 of the training domain − cross-domain Macro-F1, averaged over the 6 shifts; relative drop = drop / in-domain × 100. ± = standard deviation over seeds of the per-seed average._

**Table 4.3: Macro-F1 drop for each domain shift (in-domain − cross-domain)**

| Shift (train → test) | BanglaBERT | XLM-R | mBERT | mDistilBERT | TF-IDF + LR |
|---|---|---|---|---|---|
| News → Review | −0.030 ± 0.013 | −0.009 ± 0.014 | −0.013 ± 0.033 | −0.070 ± 0.028 | +0.034 |
| News → Social | +0.018 ± 0.019 | +0.043 ± 0.036 | +0.048 ± 0.060 | +0.008 ± 0.020 | +0.106 |
| Review → News | +0.125 ± 0.029 | +0.156 ± 0.021 | +0.231 ± 0.045 | +0.241 ± 0.008 | +0.212 |
| Review → Social | +0.106 ± 0.024 | +0.176 ± 0.002 | +0.200 ± 0.060 | +0.236 ± 0.022 | +0.231 |
| Social → News | +0.040 ± 0.033 | +0.021 ± 0.047 | +0.103 ± 0.033 | +0.079 ± 0.041 | +0.008 |
| Social → Review | −0.008 ± 0.038 | −0.048 ± 0.033 | −0.061 ± 0.025 | +0.001 ± 0.035 | −0.045 |

_Negative values mean the model scored higher on the unseen test domain than on its own in-domain test set. All 8 negative mean values involve the Review test set, which appears easier than the News and Social test sets; the drop therefore mixes domain shift with test-set difficulty. Mean ± std over seeds._

**Table 4.4: Per-class F1, in-domain / cross-domain**

| Model | Negative | Neutral | Positive | Neutral (all 9 cells) |
|---|---|---|---|---|
| BanglaBERT | 0.779 / 0.736 | 0.655 / 0.620 | 0.848 / 0.801 | 0.631 |
| XLM-R | 0.705 / 0.658 | 0.604 / 0.534 | 0.776 / 0.723 | 0.557 |
| mBERT | 0.635 / 0.558 | 0.517 / 0.460 | 0.700 / 0.579 | 0.479 |
| mDistilBERT | 0.611 / 0.547 | 0.500 / 0.426 | 0.628 / 0.517 | 0.451 |
| TF-IDF + LR | 0.645 / 0.575 | 0.497 / 0.407 | 0.694 / 0.580 | 0.437 |

_Each cell: mean F1 over the 3 in-domain cells / over the 6 cross-domain cells (and over seeds). Neutral is the weakest class for every model._

**Table 4.5: Computational efficiency (one Tesla T4, fp16; baseline on CPU)**

| Model | Params | Size (fp32) | Train time (s) | Peak GPU mem. train (MB) | Peak GPU mem. infer (MB) | Latency bs 1 (ms) | Throughput bs 64 (comments/s) |
|---|---|---|---|---|---|---|---|
| BanglaBERT | 110.6 M | 422 MB | 73.8 ± 0.9 | 2,747 | 2,087 | 12.9 ± 0.5 | 1,210 ± 245 |
| XLM-R | 278.0 M | 1,061 MB | 140.1 ± 1.7 | 5,379 | 4,667 | 12.7 ± 0.3 | 882 ± 110 |
| mBERT | 177.9 M | 678 MB | 112.9 ± 1.3 | 3,788 | 3,141 | 12.6 ± 0.2 | 653 ± 40 |
| mDistilBERT | 135.3 M | 516 MB | 72.5 ± 0.8 | 2,631 | 2,361 | 6.7 ± 0.3 | 1,330 ± 93 |
| TF-IDF + LR | 98 k | 1.5 MB | 1.7 ± 0.9 (CPU) | – | – | 2.9 ± 0.8 (CPU) | 5,170 ± 272 (CPU) |

_Mean ± std over each model's 9 runs (baseline: 3 runs). Train time = 8 epochs of training steps only. Latency = mean ms per comment at batch size 1 over 200 in-domain test comments after 10 warm-up passes. Throughput at batch 64, tokenisation excluded. Baseline parameters = number of LR coefficients (vocabulary size varies by training domain); size = pickled model. CPU and GPU timings are not directly comparable._

**Table 4.6: Macro-F1 on Human-labelled vs AI-labelled test rows**

| Model | In-domain: Human | In-domain: AI | Cross-domain: Human | Cross-domain: AI |
|---|---|---|---|---|
| BanglaBERT | 0.739 ± 0.008 | 0.765 ± 0.015 | 0.705 ± 0.020 | 0.718 ± 0.011 |
| XLM-R | 0.666 ± 0.016 | 0.695 ± 0.019 | 0.624 ± 0.012 | 0.631 ± 0.017 |
| mBERT | 0.614 ± 0.011 | 0.603 ± 0.010 | 0.543 ± 0.023 | 0.520 ± 0.022 |
| mDistilBERT | 0.576 ± 0.006 | 0.562 ± 0.026 | 0.511 ± 0.022 | 0.482 ± 0.003 |
| TF-IDF + LR | 0.607 | 0.597 | 0.527 | 0.522 |

_Test rows: 287 Human-labelled, 322 AI-labelled (per domain in Table 3.2). Mean over cells, ± std over seeds. Descriptive only; no significance test. Subsets are small (59 Human rows in the News test set), so differences of a few points should not be over-interpreted._

