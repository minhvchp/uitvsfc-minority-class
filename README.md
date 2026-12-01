# An Analysis of Factors Limiting Minority-Class Performance in Sentiment and Topic Classification of Vietnamese Student Feedback (UIT-VSFC)

**Vu Cong Minh\*, Bui Manh Duc** (\* corresponding author)

Status: **under review, TNU Journal of Science and Technology** (manuscript #17621, revision).

This repository contains the code, configuration, run metadata, result tables and relabeling data for a study of class-imbalance methods on the two tasks of UIT-VSFC: sentiment (Negative / Neutral / Positive) and topic (Lecturer / Training program / Facility / Other). The minority classes are Neutral and Other.

**What we compared.** Cross-entropy (CE) was compared with five imbalance methods: weighted CE, focal loss, class-balanced loss, oversampling and post-hoc logit adjustment. The models were PhoBERT-v2 (multi-task and single-task), XLM-R and ViSoBERT (multi-task). Every main configuration was trained with 5 seeds (42–46) on one GPU model (RTX 3090).

**What we found:**
- No method beat CE after Holm correction (0/32 comparisons for macro-F1 and 0/32 for minority-class F1).
- Seed-to-seed variation was larger than the differences between methods, and the best method changed when the seeds changed.
- Retraining the same configuration with the same seed on a different GPU moved the results by about one seed standard deviation.
- A stratified random relabeling of the test set estimated that roughly 10% of labels may be wrong, concentrated in the two minority classes.

The study followed a protocol frozen before any new run (`docs/PROTOCOL_REVISION.md`). Every deviation is logged in that file with a timestamp.

## Requirements

- Python **3.12.10**: `python -m venv .venv`, activate it, then `pip install -r requirements.txt` (versions pinned; the `torch==2.14.1+cu130` wheel is fetched from the PyTorch index given at the top of the file). The `.ps1` queues expect the environment at `.venv/`.
- **Java JDK 8 or newer**, on `PATH` (or with `JAVA_HOME` set), needed by VnCoreNLP word segmentation (`py_vncorenlp`). Download VnCoreNLP with `python scripts/get_vncorenlp.py` (run once, before `01_prepare_data.py`): it downloads the VnCoreNLP jar and word-segmentation model (~28 MB) to `vncorenlp/` and checks their SHA-256. The downloader built into `py_vncorenlp` calls `wget` and fails on Windows.
- GPU used for all reported runs: **NVIDIA GeForce RTX 3090 (24 GB)**, CUDA 13.0. Seeds 42–44 of the original submission were trained on an RTX 4060 Laptop GPU (8 GB); those runs are reported only in the hardware comparison (S7) and the method-selection history (S3).
- `python scripts/00_check_environment.py` checks the GPU, Java and the libraries.

## Data

This repository **does not redistribute UIT-VSFC**: no sentence text is included anywhere, not even in predictions or relabeling files.

1. Get UIT-VSFC from its official source (the UIT NLP group; request and download it under their terms).
2. Place the files so that each split has `sents.txt`, `sentiments.txt` and `topics.txt`:

```
data/raw/UIT-VSFC/
├── train/{sents.txt, sentiments.txt, topics.txt}
├── dev/{sents.txt, sentiments.txt, topics.txt}
└── test/{sents.txt, sentiments.txt, topics.txt}
```

The path is set in `config/default.yaml` (`paths.raw_dir`). `scripts/01_prepare_data.py` stops if the split sizes differ from the published ones (11,426 / 1,583 / 3,166).

All files in this repository refer to sentences by `split` and `idx`, the 0-based line number in `sents.txt` of that split.

## Reproduce

See **[docs/REPRODUCE.md](docs/REPRODUCE.md)**. In short:

```bash
python scripts/01_prepare_data.py && python scripts/02_tokenize.py               # data -> data/interim, data/processed
python scripts/04_train_model.py --arch multitask --model phobert-v2 --loss ce --seed 42   # one run -> runs/<run_name>/
python scripts/run_queue.py --queue Q1_A --dry_run                               # one revision queue (drop --dry_run to train)
```

To rebuild the tables without retraining:
1. Copy `runs_meta/` to `runs/`.
2. Unzip the predictions archive (see "Predictions") into `runs/`.
3. Run the table scripts listed in `docs/REPRODUCE.md`.

## Results

| Paper item | Files |
|---|---|
| Table 1 (data) | `results/legacy_submitted/tables/T1_data_stats.*` |
| Table 2 (main results, 5 seeds, RTX 3090) | `results/main/T11_main_5seed.*` |
| Table 3 (method vs seed variance) | `results/main/T13_variance.*` |
| Table 4 (imbalance vs absolute scarcity) | `results/main/T16b_scarcity_3090.*`, figure `results/main/F12_scarcity.*` |
| Figure 2 (relabeling) | `results/main/Fig2_relabel.*` |
| S1 significance tests | `results/S1/` (T12, T_sig_*) |
| S2 main results, all cells | `results/S2/` (T11, T11b, T11c) |
| S3 variance and dev-based selection | `results/S3/` (T13, T18) |
| S4 learning rate | `results/S4/` (T14) |
| S5 focal γ / class-balanced β | `results/S5/` (T15, T15b) |
| S6 near-duplicates | `results/S6/` (T19, T19b) |
| S7 hardware and re-inference | `results/S7/` (R0_reeval, T17, T17b, T17c) |
| S8 ViSoBERT tokenizer | `results/S8/` (T10, tokenizer logs with sentences removed) |
| S9 relabeling | `results/S9/` (T20, T20b, T20c, T20d, T20e, F11) |
| S10 protocol | `docs/PROTOCOL_REVISION.md` |
| Original submission (for comparison) | `results/legacy_submitted/` (T1–T10, F1–F10) |
| Automated checks | `results/checks/` (leakage reports, run inventories) |
| All runs | `results/runs_index.csv` (one row per run), `runs_meta/<run>/` |

Tables come as `.csv` (full precision) and `.md` (rounded, with notes). Files ending in `_mixed` are the earlier version that mixed GPUs (seeds 42–44 on RTX 4060, seeds 45–46 on RTX 3090); they are kept for comparison only.

## Relabeling data

See **[relabel/README.md](relabel/README.md)**. It covers two rounds, three annotators (A, B, C), labels only, and how to join them with UIT-VSFC through `idx`. The annotation guidelines are in `docs/annotation_guidelines.md`.

## Protocol and deviations

`docs/PROTOCOL_REVISION.md` was frozen on 2026-11-28 before any new run. Its frozen part is the 10,768 bytes starting at the line `# PROTOCOL_REVISION`, with SHA-256:

```
a78935d7ef053dd44d047c0980286afaa02fd3ff3ddaefe3a1774e39998420e5
```

Check it with `python scripts/protocol_log.py --verify`. Later changes are only appended to the dated log at the end of that file. In this public copy, two log lines were anonymized (annotator initials removed from file names); see the note at the top of the file. The original protocol of the submission is `docs/PROTOCOL.md`, and the audit of the submission against its data is `docs/AUDIT_2026-11.md`.

## Predictions

Per-run predictions are distributed as a GitHub Release asset: **`predictions_all_runs.zip`**. The archive covers 284 runs and contains `idx`, numeric gold labels, numeric predictions and logits, but no sentence text.

- Download: **TODO (Release URL, filled after publishing)**
- Size: 38,521,829 bytes
- SHA-256: `f25fb07e45714c8535700fa2641f95417224da443ac713877ddd815c018f3329`

## License and citation

- Code: MIT License (`LICENSE`).
- UIT-VSFC remains under its own terms and is not included.
- Please cite the paper (see `CITATION.cff`): Vu Cong Minh, Bui Manh Duc. *An Analysis of Factors Limiting Minority-Class Performance in Sentiment and Topic Classification of Vietnamese Student Feedback (UIT-VSFC)*. TNU Journal of Science and Technology, under review (manuscript #17621).
