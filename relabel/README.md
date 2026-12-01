# Relabeling data (labels only, no sentence text)

Two rounds of independent relabeling of UIT-VSFC **test** sentences. Annotators are identified only as **A**, **B** and **C**. Sentence text is not included; join with the official UIT-VSFC test split by `idx`, the 0-based line number in `test/sents.txt`.

```python
import pandas as pd
sents = open("data/raw/UIT-VSFC/test/sents.txt", encoding="utf-8").read().splitlines()
r2 = pd.read_csv("relabel/round2_labels.csv")
r2["sentence"] = r2["idx"].map(lambda i: sents[i])
```

Label values: sentiment `Negative`, `Neutral`, `Positive`; topic `Lecturer`, `Training program`, `Facility`, `Other`. The guidelines given to annotators are in `docs/annotation_guidelines.md`. Annotators saw no original labels and no model predictions.

## `round1_labels.csv`: 122 rows, 116 distinct sentences (not a random sample)

Round 1 contains the Neutral and Other test sentences that the model most often got wrong (`group = model_error`), plus 20 + 20 control sentences (`group = control`). Six sentences appear twice (rows), to check self-consistency.

| Column | Meaning |
|---|---|
| `split`, `idx`, `row` | test split, sentence index, row number on the form |
| `group`, `class` | `model_error` / `control`; the minority class the row was selected for (`Neutral` / `Other`) |
| `orig_sentiment`, `orig_topic` | original UIT-VSFC labels |
| `model_majority_pred` | most frequent prediction of the models for the task of `class` |
| `A_*`, `B_*` | labels of annotators A and B (official forms); `*_has_note` = the annotator wrote a free-text note (note text not released) |
| `A_v1512_*` | an earlier, incomplete save of annotator A's form (15:12 UTC); used only for the sensitivity analysis in Table S9 (T20c) |

## `round2_labels.csv`: 190 rows (stratified random sample)

Round 2 holds 180 sentences sampled at random within the 12 strata (original sentiment × original topic) of the test set (`group = stratified_random`), plus 10 sentences repeated from round 1 (`group = repeat_of_round1`, with `round1_row`).

| Column | Meaning |
|---|---|
| `stratum`, `stratum_N_test`, `stratum_n_sample`, `stratum_weight_N_over_n` | stratum, its size in the test set, its sample size, and the weight N/n used for whole-test estimates |
| `model_majority_pred_sentiment`, `model_majority_pred_topic` | most frequent prediction of 18 PhoBERT multi-task runs |
| `A_*`, `B_*`, `C_*` | labels of annotators A, B, C |

**Main analysis = A + B** (pre-registered). Annotator C was added later as a robustness check (protocol deviation logged on 2026-12-01 07:57).

The two rounds feed Figure 2 (`scripts/19_figure2_relabel.py`) and Table S9: T20, T20b, T20c, T20d, T20e (`scripts/08c_relabel_analysis.py --relabel_source csv`, `scripts/14_revision_tables.py --relabel_source csv`).
