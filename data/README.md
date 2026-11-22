# Data

The dataset file `bangla_sentiment_splits.csv` is **not** included in this repository. It will not be released until the terms of use of the source platforms have been reviewed.

If you have a copy, put it here as `data/bangla_sentiment_splits.csv`. Git ignores every CSV in this folder, so it cannot be committed by accident. Then pass its path to the analysis scripts (see the main README).

## Format

UTF-8 CSV, one row per comment.

| Column | Meaning |
|---|---|
| `id` | Permanent comment id (`S00001`, `S00002`, …) |
| `text` | The comment text |
| `label` | `Negative`, `Neutral` or `Positive` |
| `domain` | `News`, `Review` or `Social` |
| `split` | `train`, `val` or `test` |
| `label_source` | `Human` or `AI`: who made the final label |
| `source` | Title of the YouTube video or product page the comment came from |

No usernames, profile links or other personal information were collected.

## Size

| Domain | Train | Val | Test | Total | Negative | Neutral | Positive | AI-labelled |
|---|---|---|---|---|---|---|---|---|
| News | 1,652 | 207 | 207 | 2,066 | 61.8% | 19.9% | 18.3% | 71.2% |
| Review | 1,587 | 198 | 199 | 1,984 | 29.4% | 34.5% | 36.1% | 32.8% |
| Social | 1,618 | 202 | 203 | 2,023 | 36.8% | 28.1% | 35.1% | 53.5% |
| **Total** | 4,857 | 607 | 609 | **6,073** | 42.9% | 27.4% | 29.7% | 52.8% |

Each domain was split once into 80% train, 10% validation and 10% test (scikit-learn, seed 42), stratified by both label and label origin.

## Sources

The comments were collected by hand from public web pages over several months, up to November 2026.

- **News:** mostly comments on the YouTube videos of Bangladeshi news channels.
- **Review:** comments on YouTube product-review videos, and product reviews from e-commerce pages (mostly the Arogga online pharmacy).
- **Social:** comments on general YouTube videos, such as vlogs, drama scenes and interviews.

## Labelling

- **Human labels (2,869, 47.2%):** made by one annotator (Khandokar Mortaja Nijul), following the team's written annotation guidelines.
- **AI labels (3,204, 52.8%):** made by Claude (Anthropic), following the same guidelines. Before it labelled anything, it was tested on 150 human-labelled comments without seeing their labels. It agreed with the human label in 83.3% of them (Cohen's kappa 0.744).
- **Review:** all labels were reviewed in two passes after labelling. Two special rules apply: condolence prayers are Positive, and sexually explicit, harassing or objectifying comments are Negative.
- **Cleaning:** 26 exact duplicates and 5 near-duplicates were removed. No text appears twice, and no comment appears in two splits or two domains.

The `label_source` column is never used as a model input. It is used only to report results separately for human- and AI-labelled test comments.

## Integrity check

| Check | Value |
|---|---|
| File MD5 | `6d36fa01ee44cbcf94051a754aaed37e` |
| Content fingerprint | `51198b5c9318807a81aec9a65e81de23` |

The content fingerprint is the MD5 of all rows sorted by `id`. Within a row, the columns `id, text, label, domain, split, label_source` are joined with tabs, and the rows are joined with newlines. Unlike the file MD5, it does not change if only the line endings change. The notebook and `analysis/verify.py` both check it.
