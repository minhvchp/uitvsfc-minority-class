"""BƯỚC 3 (đồ án cũ) / BƯỚC 7 (readme_v1.md): Baseline TF-IDF + NB/LR/SVM.

So sánh với PhoBERT-v2 theo readme.md mục 2.5. TF-IDF vectorizer CHỈ fit trên
train (không rò rỉ, mục 12.1). Siêu tham số (C, alpha...) GIỮ MẶC ĐỊNH của
sklearn, KHÔNG tinh chỉnh theo dev - baseline chỉ để so sánh tương đối, không
phải trọng tâm bài báo (ghi rõ theo mục 12.3, xem docs/PROGRESS.md).

Checkpoint cũ (giữ nguyên): checkpoints/baselines/<task>_<model>.joblib + {task}_metrics.json
Log chuẩn mục 6 (mới, Bước 7): runs/<task>__tfidf-{nb|lr|svm}__none__s0/
    {metrics_dev.json, metrics_test.json, predictions_dev.csv, predictions_test.csv}

Cách chạy:
    python scripts/03_train_baselines.py
    python scripts/03_train_baselines.py --force
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import yaml

from src.baselines.tfidf_baselines import (
    MODEL_BUILDERS,
    build_vectorizer,
    save_model,
    train_and_eval_one,
)
from src.config import load_config, project_root
from src.evaluation.evaluate import save_metrics_json
from src.utils.checkpoint import mark_stage_done, skip_or_run
from src.utils.logging_utils import get_logger

logger = get_logger("train_baselines")

TASKS = {"sentiment": "sentiment_label", "topic": "topic_label"}
SHORT_NAME = {"naive_bayes": "nb", "logistic_regression": "lr", "svm": "svm"}


def save_baseline_run(root, task, model_name, model, vectorizer, dfs, label_col, dev_metrics, test_metrics):
    """Xuất 1 baseline theo định dạng chung mục 6 (Bước 7)."""
    short = SHORT_NAME[model_name]
    run_name = f"{task}__tfidf-{short}__none__s0"
    run_dir = root / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    y_dev_pred = model.predict(vectorizer.transform(dfs["dev"]["seg_sentence"]))
    y_test_pred = model.predict(vectorizer.transform(dfs["test"]["seg_sentence"]))

    save_metrics_json({task: dev_metrics}, run_dir / "metrics_dev.json")
    save_metrics_json({task: test_metrics}, run_dir / "metrics_test.json")
    pd.DataFrame(
        {
            "idx": range(len(dfs["dev"])), "sentence": dfs["dev"]["sentence"].tolist(),
            f"true_{task}": dfs["dev"][label_col].tolist(), f"pred_{task}": list(y_dev_pred),
        }
    ).to_csv(run_dir / "predictions_dev.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {
            "idx": range(len(dfs["test"])), "sentence": dfs["test"]["sentence"].tolist(),
            f"true_{task}": dfs["test"][label_col].tolist(), f"pred_{task}": list(y_test_pred),
        }
    ).to_csv(run_dir / "predictions_test.csv", index=False, encoding="utf-8-sig")
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "run_name": run_name, "task": task, "model": f"tfidf-{short}", "loss": "none", "seed": 0,
                "note": "Baseline cổ điển. Siêu tham số giữ mặc định sklearn, không tinh chỉnh theo dev (mục 12.3).",
            },
            allow_unicode=True, sort_keys=False,
        ),
        encoding="utf-8",
    )
    (run_dir / "STATUS").write_text("finished", encoding="utf-8")
    logger.info("[%s] Đã lưu định dạng chung tại %s", run_name, run_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = project_root()
    interim_dir = root / cfg.paths.interim_dir
    out_dir = root / cfg.paths.checkpoints_dir / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = {s: pd.read_parquet(interim_dir / f"{s}.parquet") for s in ("train", "dev", "test")}

    for task, label_col in TASKS.items():
        label_names = cfg.labels[task]
        params = {
            "task": task,
            "max_features": cfg.baselines.max_features,
            "ngram_range": list(cfg.baselines.ngram_range),
            "n_train": len(dfs["train"]),
        }

        if not skip_or_run(out_dir, f"baseline_{task}", params, args.force):
            logger.info("[%s] Baseline đã train trước đó, bỏ qua (dùng --force để chạy lại).", task)
            continue

        logger.info("[%s] Fit TF-IDF vectorizer...", task)
        vectorizer = build_vectorizer(cfg.baselines.max_features, cfg.baselines.ngram_range)
        vectorizer.fit(dfs["train"]["seg_sentence"])
        save_model(vectorizer, out_dir / f"{task}_vectorizer.joblib")

        all_metrics = {}
        for model_name in MODEL_BUILDERS:
            logger.info("[%s] Train %s...", task, model_name)
            model, metrics = train_and_eval_one(
                model_name,
                vectorizer,
                dfs["train"]["seg_sentence"].tolist(),
                dfs["train"][label_col].tolist(),
                dfs["dev"]["seg_sentence"].tolist(),
                dfs["dev"][label_col].tolist(),
                dfs["test"]["seg_sentence"].tolist(),
                dfs["test"][label_col].tolist(),
                label_names,
            )
            save_model(model, out_dir / f"{task}_{model_name}.joblib")
            all_metrics[model_name] = metrics
            logger.info(
                "[%s/%s] test acc=%.4f f1_macro=%.4f",
                task, model_name, metrics["test"]["accuracy"], metrics["test"]["f1_macro"],
            )
            save_baseline_run(root, task, model_name, model, vectorizer, dfs, label_col, metrics["dev"], metrics["test"])

        save_metrics_json(all_metrics, out_dir / f"{task}_metrics.json")
        mark_stage_done(out_dir, f"baseline_{task}", params)


if __name__ == "__main__":
    main()
