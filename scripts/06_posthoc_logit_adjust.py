"""BƯỚC 6: Logit adjustment sau huấn luyện (readme_v1.md mục 4.2 + Bước 6).

KHÔNG train lại. Đọc predictions_dev.csv/predictions_test.csv (có logits) của các
run --loss=ce đã `finished`. Với mỗi nhiệm vụ, tìm tau trong lưới [0.0, 2.0] bước
0.1 theo macro-F1 trên DEV: z' = z - tau*log(prior_train), rồi áp đúng tau đó lên
logits test. Ghi thành một run "ảo" cùng định dạng file như run thật:
    {arch}__{model}__logit_adjust__s{seed}

Cách chạy:
    python scripts/06_posthoc_logit_adjust.py
    python scripts/06_posthoc_logit_adjust.py --runs_dir runs/_debug   # tự kiểm trên debug
    python scripts/06_posthoc_logit_adjust.py --force
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml

from src.config import load_config, project_root
from src.evaluation.aggregate import discover_runs
from src.evaluation.evaluate import error_analysis_table, plot_confusion_matrix, save_metrics_json
from src.training.metrics import compute_classification_metrics
from src.utils.logging_utils import get_logger

logger = get_logger("posthoc_logit_adjust")

TAU_GRID = [round(float(x), 1) for x in np.arange(0.0, 2.0 + 1e-9, 0.1)]


def train_log_prior(interim_dir: Path, task: str, label_names: list[str]) -> np.ndarray:
    """log(prior) của nhiệm vụ, tính CHỈ từ tập train (mục 12.1 - không rò rỉ)."""
    df = pd.read_parquet(interim_dir / "train.parquet")
    label_col = "sentiment_label" if task == "sentiment" else "topic_label"
    counts = df[label_col].value_counts()
    n = len(df)
    prior = np.array([counts.get(i, 0) / n for i in range(len(label_names))], dtype=float)
    return np.log(np.clip(prior, 1e-12, None))


def logit_cols(df: pd.DataFrame, task: str, num_classes: int) -> np.ndarray:
    return np.stack([df[f"logit_{task}_{c}"].to_numpy() for c in range(num_classes)], axis=1)


def adjust_and_predict(logits: np.ndarray, log_prior: np.ndarray, tau: float) -> np.ndarray:
    return (logits - tau * log_prior[None, :]).argmax(axis=1)


def search_best_tau(dev_df: pd.DataFrame, task: str, label_names: list[str], log_prior: np.ndarray):
    num_classes = len(label_names)
    logits = logit_cols(dev_df, task, num_classes)
    y_true = dev_df[f"true_{task}"].to_numpy()
    rows, best_tau, best_f1 = [], 0.0, -1.0
    for tau in TAU_GRID:
        y_pred = adjust_and_predict(logits, log_prior, tau)
        f1 = compute_classification_metrics(y_true, y_pred, label_names)["f1_macro"]
        rows.append({"task": task, "tau": tau, "dev_macro_f1": f1})
        if f1 > best_f1:
            best_f1, best_tau = f1, tau
    return best_tau, best_f1, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--runs_dir", default="runs", help="Mặc định 'runs'; dùng 'runs/_debug' để tự kiểm.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--suffix", default="", help="Mặc định '' = chỉ run CE không hậu tố (như cũ). 'hw3090' = run CE __hw3090 -> run ảo ..._logit_adjust__s<seed>__hw3090.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = project_root()
    runs_dir = root / args.runs_dir
    interim_dir = root / cfg.paths.interim_dir

    if args.suffix:
        ce_runs = [r for r in discover_runs(runs_dir, include_suffixed=True) if r.loss == "ce" and r.suffix == args.suffix]
    else:
        ce_runs = [r for r in discover_runs(runs_dir) if r.loss == "ce"]
    if not ce_runs:
        logger.warning("Không tìm thấy run --loss=ce nào đã finished trong %s.", runs_dir)
        return
    logger.info("Tìm thấy %d run CE để hiệu chỉnh logit.", len(ce_runs))

    n_done = 0
    for run in ce_runs:
        dev_df = run.predictions("dev")
        test_df = run.predictions("test")
        if dev_df is None or test_df is None:
            logger.warning("[%s] Thiếu predictions_dev/test.csv, bỏ qua.", run.run_name)
            continue

        virtual_name = f"{run.arch}__{run.model}__logit_adjust__s{run.seed}" + (f"__{args.suffix}" if args.suffix else "")
        out_dir = runs_dir / virtual_name
        if out_dir.exists() and not args.force:
            status_path = out_dir / "STATUS"
            if status_path.exists() and status_path.read_text(encoding="utf-8").strip() == "finished":
                logger.info("[%s] Đã có, bỏ qua (dùng --force để tính lại).", virtual_name)
                continue
        out_dir.mkdir(parents=True, exist_ok=True)

        tasks = run.tasks()
        tau_rows: list[dict] = []
        all_dev_metrics, all_test_metrics, chosen_tau = {}, {}, {}
        dev_pred_out = dev_df[["idx", "sentence"]].copy()
        test_pred_out = test_df[["idx", "sentence"]].copy()

        for task in tasks:
            label_names = cfg.labels[task]
            num_classes = len(label_names)
            log_prior = train_log_prior(interim_dir, task, label_names)
            best_tau, best_dev_f1, rows = search_best_tau(dev_df, task, label_names, log_prior)
            tau_rows.extend(rows)
            chosen_tau[task] = best_tau

            dev_pred = adjust_and_predict(logit_cols(dev_df, task, num_classes), log_prior, best_tau)
            test_pred = adjust_and_predict(logit_cols(test_df, task, num_classes), log_prior, best_tau)

            dev_metrics = compute_classification_metrics(dev_df[f"true_{task}"].to_numpy(), dev_pred, label_names)
            test_metrics = compute_classification_metrics(test_df[f"true_{task}"].to_numpy(), test_pred, label_names)
            all_dev_metrics[task] = dev_metrics
            all_test_metrics[task] = test_metrics

            dev_pred_out[f"true_{task}"] = dev_df[f"true_{task}"]
            dev_pred_out[f"pred_{task}"] = dev_pred
            test_pred_out[f"true_{task}"] = test_df[f"true_{task}"]
            test_pred_out[f"pred_{task}"] = test_pred
            for c in range(num_classes):
                dev_pred_out[f"logit_{task}_{c}"] = dev_df[f"logit_{task}_{c}"]
                test_pred_out[f"logit_{task}_{c}"] = test_df[f"logit_{task}_{c}"]

            plot_confusion_matrix(
                test_metrics["confusion_matrix"], label_names, out_dir / f"confusion_{task}.png",
                f"Confusion matrix - {task} (logit_adjust, tau={best_tau})",
            )
            errors = error_analysis_table(
                test_df["sentence"].tolist(), test_df[f"true_{task}"].tolist(), test_pred.tolist(), label_names
            )
            errors.to_csv(out_dir / f"errors_test_{task}.csv", index=False, encoding="utf-8-sig")

            logger.info(
                "[%s/%s] tau*=%.1f (dev_f1_macro=%.4f) -> test f1_macro=%.4f",
                virtual_name, task, best_tau, best_dev_f1, test_metrics["f1_macro"],
            )

        pd.DataFrame(tau_rows).to_csv(out_dir / "tau_search.csv", index=False, encoding="utf-8-sig")
        save_metrics_json({**all_dev_metrics, "tau": chosen_tau, "source_run": run.run_name}, out_dir / "metrics_dev.json")
        save_metrics_json({**all_test_metrics, "tau": chosen_tau, "source_run": run.run_name}, out_dir / "metrics_test.json")
        dev_pred_out.to_csv(out_dir / "predictions_dev.csv", index=False, encoding="utf-8-sig")
        test_pred_out.to_csv(out_dir / "predictions_test.csv", index=False, encoding="utf-8-sig")

        virtual_config = {
            **(run.config() or {}),
            "run_name": virtual_name,
            "loss": "logit_adjust",
            "source_run": run.run_name,
            "tau": chosen_tau,
            "note": "Hiệu chỉnh sau huấn luyện (logit adjustment), không train lại. Xem readme_v1.md mục 4.2.",
        }
        (out_dir / "config.yaml").write_text(yaml.safe_dump(virtual_config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        (out_dir / "STATUS").write_text("finished", encoding="utf-8")
        n_done += 1

    logger.info("Hoàn tất logit adjustment: %d/%d run CE đã xử lý.", n_done, len(ce_runs))


if __name__ == "__main__":
    main()
