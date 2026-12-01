# REPRODUCE: commands for every table and figure

All commands run from the repository root with the Python environment from `requirements.txt` (Windows PowerShell shown; on Linux or macOS use `/` and run the `.ps1` queues' commands with `python scripts/run_queue.py`). Scripts write to `paper_assets/revision/` unless stated otherwise. Compare their output with the copies in `results/`.

## 0. Environment and data

```powershell
python scripts/00_check_environment.py          # GPU, Java, libraries
python scripts/get_vncorenlp.py                 # VnCoreNLP jar + word segmenter -> vncorenlp/ (SHA-256 checked)
# put UIT-VSFC in data/raw/UIT-VSFC/{train,dev,test}/ (see README.md)
python scripts/01_prepare_data.py               # normalize + VnCoreNLP segmentation -> data/interim/, test_overlap_ids.json
python scripts/02_tokenize.py --model phobert-v2  # -> data/processed/ (repeat with --model xlmr, --model visobert-spm)
```

## 1. Training (GPU)

| What | Command |
|---|---|
| One run | `python scripts/04_train_model.py --arch multitask --model phobert-v2 --loss ce --seed 42` |
| Quick self-test (256 sentences, 1 epoch, `runs/_debug/`) | add `--debug` |
| TF-IDF baselines | `python scripts/03_train_baselines.py` |
| Original phases 1 and 2 (seeds 42–44 of the submission) | `python scripts/run_all.py --phase 1 --seeds 42 43 44` (and `--phase 2`); add `--dry_run` to list only |
| Revision queues | `powershell -ExecutionPolicy Bypass -File scripts\queues\Q1_A.ps1` (Q1_A, Q1_B, Q2_A, Q2_B, Q3, Q4, Q5_A, Q5_B), or `python scripts/run_queue.py --queue Q1_A [--dry_run]` |
| Post-hoc logit adjustment (virtual runs, no training) | `python scripts/06_posthoc_logit_adjust.py` and `--suffix hw3090` |

Run names: `{arch}__{model}__{loss}__s{seed}[__suffix]`. Suffixes mark hyper-parameter variants (`__lr1e-5`, `__g0.5`, `__b0.999`, `__us1to1`, `__minfrac0.25`, …). The suffix `__hw3090` marks seed 42–44 runs retrained on the RTX 3090.

The tables use 5 seeds per configuration, all on the RTX 3090: seeds 42–44 come from the `__hw3090` runs, seeds 45–46 from the runs without a suffix. The selection logic is in `scripts/hw_select.py`; pass `--hardware mixed` for the earlier mixed-GPU version.

## 2. Rebuild the tables from the released predictions (no GPU)

```powershell
Copy-Item -Recurse runs_meta runs                       # config, env, metrics, history of every run
Expand-Archive predictions_all_runs.zip -DestinationPath runs   # adds predictions_{dev,test}.csv to each run
New-Item -ItemType Directory -Force paper_assets\revision | Out-Null
Copy-Item results\S7\R0_reeval.csv paper_assets\revision\      # T17 part A needs the old checkpoints (not released)
```

Then run, in this order:

| Step | Command | Produces (compare with) |
|---|---|---|
| a | `python scripts/audit/a02_data.py`; `python scripts/audit/a04_results.py` | `audit/idx_only/` (inputs of T11b, T19); a02 needs `data/raw` and `data/interim` |
| b | `python scripts/07b_significance_revision.py`; `--hardware mixed`; `--hardware mixed --seeds 42 43 44` | `T_sig_*` → `results/S1/` |
| c | `python scripts/12_variance_decomposition.py`; `--hardware mixed`; `--hardware mixed --seeds 42 43 44` | `T13_variance_*` → `results/S3/` |
| d | `python scripts/08c_relabel_analysis.py --relabel_source csv --round 1` (exits with code 3: 11 documented MISMATCHes vs. the pre-registered expected values, see T20) | `relabel1_analysis.csv` |
| e | `python scripts/08c_relabel_analysis.py --relabel_source csv --round 1 --r1_version v1512 --out_dir paper_assets/revision/relabel1_supervisor_check` | sensitivity copy for T20, T20c |
| f | `python scripts/08c_relabel_analysis.py --relabel_source csv --round 2`; then `--round 2 --annotators ABC` | `relabel2_*`, T20d, T20e → `results/S9/` |
| g | `python scripts/14_revision_tables.py --hardware mixed --only T11 T12 T13 T15 T19` | `*_mixed` (needed by T11c) |
| h | `python scripts/14_revision_tables.py --relabel_source csv` | T11–T20c → `results/main`, `S2`–`S9` |
| i | `python scripts/18_hw_controlled_tables.py` | T15b, T16b, T17b, T17c → `results/main`, `S5`, `S7` |
| j | `python scripts/15_revision_figures.py`; `python scripts/19_figure2_relabel.py` | F11, F12, Figure 2 → `results/main`, `S9` |

The randomization tests (07b, T14, T15, T15b) use 10,000 permutations and 10,000 hierarchical-bootstrap draws with fixed RNG seeds, so they reproduce exactly. They take a few minutes each.

## 3. Original submission (`scripts/legacy/`)

```powershell
python scripts/legacy/make_tables.py --seeds 42 43 44    # T1-T5, T7-T10 -> paper_assets/revision/tables_auto/
python scripts/legacy/make_figures.py --seeds 42 43 44   # F1-F10 -> paper_assets/revision/figures_auto/
python scripts/legacy/07_significance.py                 # T6 -> paper_assets/tables/ (see the limits below)
```

Limits of the legacy scripts:
- The submission used seeds 42–44, which at the time were the only seeds; pass `--seeds 42 43 44`.
- `07_significance.py` has no seed option. Run it on a `runs/` folder that holds only the seed 42–44 runs without a suffix, or use `07b_significance_revision.py --hardware mixed --seeds 42 43 44`, which reproduces T6's Δ, p-values and CIs exactly (only the Holm-adjusted p-values differ, because 07b does not round p before adjusting).
- The 12 ViSoBERT runs with the faulty tokenizer are not released (one summary row in `results/runs_index.csv`), so the ViSoBERT rows of T5/T10 cannot be rebuilt from this repository.
- `make_tables.py` also writes an error analysis containing sentence text: keep that output private.

The released outputs of the submission are in `results/legacy_submitted/`, with sentence columns removed.

## 4. Other checks

| What | Command |
|---|---|
| Data leakage checks | `python scripts/check_leakage.py --out_dir paper_assets/revision/leakage` (reports: `results/checks/`) |
| ViSoBERT tokenizer (S8) | `python scripts/09_diagnose_tokenizers.py`; `python scripts/10_verify_visobert_spm.py` |
| Re-inference of old checkpoints (S7, T17 A; needs checkpoints) | `python scripts/11_reeval_checkpoint.py` |
| Run inventory of a queue | `python scripts/13_queue_inventory.py --queues Q5_A Q5_B --code_hash 7592079afa` |
| Protocol integrity | `python scripts/protocol_log.py --verify` |
