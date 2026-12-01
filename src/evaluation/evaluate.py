"""Xuất báo cáo đánh giá: classification report, confusion matrix, phân tích lỗi."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from src.training.metrics import compute_classification_metrics


def save_metrics_json(metrics: dict, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_confusion_matrix(cm: list[list[int]], label_names: list[str], out_path: str | Path, title: str) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def error_analysis_table(
    texts: list[str], y_true: list[int], y_pred: list[int], label_names: list[str], max_rows: int = 200
) -> pd.DataFrame:
    rows = [
        {
            "sentence": t,
            "true_label": label_names[yt],
            "pred_label": label_names[yp],
        }
        for t, yt, yp in zip(texts, y_true, y_pred)
        if yt != yp
    ]
    return pd.DataFrame(rows[:max_rows])


@torch.no_grad()
def run_inference(model, arch: str, loader, device) -> dict[str, dict]:
    """Suy luận trên loader, trả về {task: {"y_true": [...], "y_pred": [...], "logits": np.ndarray}}."""
    model.eval()
    tasks = ["sentiment", "topic"] if arch == "multitask" else [arch]
    out = {t: {"y_true": [], "y_pred": [], "logits": []} for t in tasks}

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        if arch == "multitask":
            sentiment_logits, topic_logits = model(batch["input_ids"], batch["attention_mask"])
            logits_map = {"sentiment": sentiment_logits, "topic": topic_logits}
        else:
            logits_map = {arch: model(batch["input_ids"], batch["attention_mask"])}

        for task, logits in logits_map.items():
            label_key = f"{task}_label"
            out[task]["y_true"].extend(batch[label_key].cpu().tolist())
            out[task]["y_pred"].extend(logits.argmax(dim=-1).cpu().tolist())
            out[task]["logits"].append(logits.detach().cpu().numpy())

    for task in tasks:
        out[task]["logits"] = np.concatenate(out[task]["logits"], axis=0)
    return out


def evaluate_and_save(
    model,
    arch: str,
    device,
    loader,
    cfg,
    sentences: list[str],
    out_dir: str | Path,
    split_name: str,
    save_errors: bool = False,
    save_confusion: bool = False,
    extra_meta: dict | None = None,
    idx: list[int] | None = None,
) -> dict:
    """Suy luận + lưu metrics_<split>.json và predictions_<split>.csv (kèm logits -
    bắt buộc theo mục 6.1, vì logit adjustment/kiểm định/phân tích lỗi dựa vào file này
    mà không cần nạp lại checkpoint). errors_test_<task>.csv và confusion_<task>.png
    chỉ sinh khi save_errors/save_confusion=True (dùng cho split test, mục 6.1)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = run_inference(model, arch, loader, device)
    tasks = list(results.keys())

    row_idx = idx if idx is not None else list(range(len(sentences)))
    pred_df = pd.DataFrame({"idx": row_idx, "sentence": sentences})
    all_metrics: dict = {}

    for task in tasks:
        yt, yp, logits = results[task]["y_true"], results[task]["y_pred"], results[task]["logits"]
        label_names = cfg.labels[task]

        metrics = compute_classification_metrics(yt, yp, label_names)
        all_metrics[task] = metrics

        pred_df[f"true_{task}"] = yt
        pred_df[f"pred_{task}"] = yp
        for ci, cname in enumerate(label_names):
            pred_df[f"logit_{task}_{ci}"] = logits[:, ci]

        if save_confusion:
            plot_confusion_matrix(
                metrics["confusion_matrix"], label_names, out_dir / f"confusion_{task}.png",
                f"Confusion matrix - {task} ({split_name})",
            )
        if save_errors:
            errors = error_analysis_table(sentences, yt, yp, label_names)
            errors.to_csv(out_dir / f"errors_{split_name}_{task}.csv", index=False, encoding="utf-8-sig")

    metrics_out = dict(all_metrics)
    if extra_meta:
        metrics_out.update(extra_meta)
    save_metrics_json(metrics_out, out_dir / f"metrics_{split_name}.json")
    pred_df.to_csv(out_dir / f"predictions_{split_name}.csv", index=False, encoding="utf-8-sig")

    return all_metrics
