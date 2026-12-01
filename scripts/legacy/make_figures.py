"""BƯỚC 9: Hình cho bài báo (readme_v1.md mục 8.1).

Mỗi hình lưu PNG 300dpi + PDF (vector) + .csv chứa đúng số liệu đã vẽ, vào
paper_assets/figures/. Font DejaVu Sans (hiển thị đúng tiếng Việt). Mỗi phương
pháp dùng 1 màu cố định trên mọi hình (bảng màu đã kiểm định colorblind-safe,
xem skill dataviz / references/palette.md). --lang en để xuất nhãn tiếng Anh.

Không dùng tiêu đề dạng "Fx - ..." (số hình đã có trong tên file); tên hiển thị
phương pháp dùng dạng đầy đủ (CE, Weighted CE, Focal, CB, Oversampling, Logit
adj.) thay vì tên biến nội bộ.

Cách chạy:
    python scripts/make_figures.py
    python scripts/make_figures.py --runs_dir runs/_debug --lang vi   # tự kiểm
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "DejaVu Sans"

from src.config import load_config, project_root
from src.evaluation.aggregate import RunInfo, discover_runs, is_baseline, mean_std
from src.training.losses import LOSS_NAMES
from src.utils.logging_utils import get_logger

logger = get_logger("make_figures")

METHODS = list(LOSS_NAMES) + ["logit_adjust"]
MAIN_MODEL = "phobert-v2"

# Tên hiển thị cho bài báo (khác tên biến nội bộ dùng trong --loss).
DISPLAY_NAMES = {
    "ce": "CE", "weighted_ce": "Weighted CE", "focal": "Focal",
    "cb": "CB", "oversample": "Oversampling", "logit_adjust": "Logit adj.",
}

# Bảng màu cố định theo phương pháp (8 màu đầu đã kiểm định colorblind-safe, thứ tự cố định).
METHOD_COLORS = {
    "ce": "#2a78d6", "weighted_ce": "#eb6834", "focal": "#1baf7a",
    "cb": "#eda100", "oversample": "#e87ba4", "logit_adjust": "#008300",
}
MODEL_COLORS = {"phobert-v2": "#2a78d6", "visobert-spm": "#eb6834", "xlmr": "#1baf7a"}
MODEL_DISPLAY = {"phobert-v2": "PhoBERT-v2", "visobert-spm": "ViSoBERT", "xlmr": "XLM-R"}
MAIN_MODEL_DISPLAY = MODEL_DISPLAY[MAIN_MODEL]
# Mô hình hiển thị ở F9/F10: 'visobert-spm' (SentencePiece gốc, đã sửa lỗi tokenizer -
# xem docs/PROGRESS.md) thay cho 'visobert' cũ (tokenizer transformers tự chuyển đổi SAI).
PHASE2_MODELS = ["phobert-v2", "visobert-spm", "xlmr"]

LABELS = {
    "vi": {
        "sentiment": "Cảm xúc", "topic": "Chủ đề", "macro_f1": "Macro-F1 (%)",
        "accuracy": "Accuracy (%)", "method": "Phương pháp", "epoch": "Epoch",
        "multitask": "Đa nhiệm", "singletask": "Đơn nhiệm", "split": "Tập dữ liệu",
        "pct": "Tỷ lệ (%)", "label": "Nhãn", "precision": "Precision", "recall": "Recall",
        "tau": "τ", "model": "Mô hình", "delta_f1": "Chênh lệch Macro-F1 (đa nhiệm - đơn nhiệm, điểm %)",
        "actual": "Thực tế", "predicted": "Dự đoán", "macro_f1_dev": "Macro-F1 trên dev (%)",
        "delta_f1_vs_ce": "Chênh lệch Macro-F1 so với CE (điểm %)",
    },
    "en": {
        "sentiment": "Sentiment", "topic": "Topic", "macro_f1": "Macro-F1 (%)",
        "accuracy": "Accuracy (%)", "method": "Method", "epoch": "Epoch",
        "multitask": "Multitask", "singletask": "Single-task", "split": "Split",
        "pct": "Percentage (%)", "label": "Label", "precision": "Precision", "recall": "Recall",
        "tau": "tau", "model": "Model", "delta_f1": "Macro-F1 delta (multitask - singletask, pp)",
        "actual": "Actual", "predicted": "Predicted", "macro_f1_dev": "Macro-F1 on dev (%)",
        "delta_f1_vs_ce": "Macro-F1 delta vs CE (pp)",
    },
}


def disp(method: str) -> str:
    return DISPLAY_NAMES.get(method, method)


def save_figure(fig, name: str, out_dir: Path, df: pd.DataFrame | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    if df is not None:
        df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    logger.info("Đã lưu %s (.png/.pdf/.csv)", out_dir / name)


def method_color(method: str) -> str:
    return METHOD_COLORS.get(method, "#898781")


# --------------------------------------------------------------------------- #
def fig_f1(root: Path, out_dir: Path, L: dict) -> None:
    path = root / "runs" / "_data_stats" / "label_distribution.csv"
    if not path.exists():
        logger.warning("F1: thiếu %s, bỏ qua.", path)
        return
    df = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, task in zip(axes, ("sentiment", "topic")):
        sub = df[df["task"] == task]
        labels = sub["label"].unique()
        splits = ["train", "dev", "test"]
        x = np.arange(len(labels))
        width = 0.25
        for i, split in enumerate(splits):
            vals = [sub[(sub["label"] == lb) & (sub["split"] == split)]["pct"].sum() for lb in labels]
            ax.bar(x + (i - 1) * width, vals, width, label=split, color=["#2a78d6", "#eb6834", "#1baf7a"][i])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_title(L["sentiment"] if task == "sentiment" else L["topic"])
        ax.set_ylabel(L["pct"])
    axes[0].legend()
    save_figure(fig, "F1_label_distribution", out_dir, df)


def fig_f2(runs: list[RunInfo], out_dir: Path, L: dict) -> None:
    rows = []
    for task in ("sentiment", "topic"):
        for method in METHODS:
            for setting, arch in ((L["multitask"], "multitask"), (L["singletask"], task)):
                group = [r for r in runs if r.arch == arch and r.model == MAIN_MODEL and r.loss == method]
                vals = [r.metrics_test()[task]["f1_macro"] for r in group if r.metrics_test() and task in r.metrics_test()]
                if not vals:
                    continue
                m, s = mean_std(vals)
                rows.append({"task": task, "method": method, "setting": setting, "mean": m * 100, "std": s * 100, "n": len(vals)})
    if not rows:
        logger.warning("F2: không có dữ liệu, bỏ qua.")
        return
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, task in zip(axes, ("sentiment", "topic")):
        sub = df[df["task"] == task]
        methods_present = [m for m in METHODS if m in sub["method"].unique()]
        x = np.arange(len(methods_present))
        for i, setting in enumerate([L["multitask"], L["singletask"]]):
            s = sub[sub["setting"] == setting].set_index("method").reindex(methods_present)
            ax.bar(x + (i - 0.5) * 0.35, s["mean"], 0.35, yerr=s["std"], label=setting,
                   color=[method_color(m) for m in methods_present], alpha=1.0 if i == 0 else 0.55, capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels([disp(m) for m in methods_present], rotation=25, ha="right")
        ax.set_title(L["sentiment"] if task == "sentiment" else L["topic"])
        ax.set_ylabel(L["macro_f1"])
    axes[0].legend()
    save_figure(fig, "F2_macro_f1_by_method", out_dir, df)


def fig_f3(runs: list[RunInfo], out_dir: Path, L: dict) -> None:
    targets = {"sentiment": "Trung lập", "topic": "Khác"}
    rows = []
    for task, label in targets.items():
        for method in METHODS:
            group = [r for r in runs if r.arch == "multitask" and r.model == MAIN_MODEL and r.loss == method]
            vals = []
            for r in group:
                m = r.metrics_test()
                if m and task in m and label in m[task]["per_class_report"]:
                    vals.append(m[task]["per_class_report"][label]["f1-score"])
            if not vals:
                continue
            mean, std = mean_std(vals)
            rows.append({"task": task, "label": label, "method": method, "mean": mean * 100, "std": std * 100, "n": len(vals)})
    if not rows:
        logger.warning("F3: không có dữ liệu, bỏ qua.")
        return
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (task, label) in zip(axes, targets.items()):
        sub = df[df["task"] == task]
        methods_present = [m for m in METHODS if m in sub["method"].unique()]
        s = sub.set_index("method").reindex(methods_present)
        x = np.arange(len(methods_present))
        for xi, m in zip(x, methods_present):
            ax.errorbar(xi, s.loc[m, "mean"], yerr=s.loc[m, "std"], fmt="o", color=method_color(m),
                        capsize=4, markersize=7, linewidth=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels([disp(m) for m in methods_present], rotation=25, ha="right")
        task_label = L["sentiment"] if task == "sentiment" else L["topic"]
        ax.set_title(f"{label} ({task_label}, {L['multitask']}, {MAIN_MODEL_DISPLAY})")
        ax.set_ylabel("F1 (%)")
        lo = (s["mean"] - s["std"]).min()
        hi = (s["mean"] + s["std"]).max()
        pad = max(1.0, (hi - lo) * 0.15)
        ax.set_ylim(max(0.0, lo - pad), min(100.0, hi + pad))
    save_figure(fig, "F3_minority_class_f1", out_dir, df)


def fig_f4(runs: list[RunInfo], out_dir: Path, L: dict) -> None:
    targets = {"sentiment": "Trung lập", "topic": "Khác"}
    rows = []
    for task, label in targets.items():
        for method in METHODS:
            group = [r for r in runs if r.arch == "multitask" and r.model == MAIN_MODEL and r.loss == method]
            prec, rec = [], []
            for r in group:
                m = r.metrics_test()
                if m and task in m and label in m[task]["per_class_report"]:
                    rep = m[task]["per_class_report"][label]
                    prec.append(rep["precision"])
                    rec.append(rep["recall"])
            if not prec:
                continue
            pm, ps = mean_std(prec)
            rm, rs = mean_std(rec)
            rows.append({"task": task, "label": label, "method": method, "precision_mean": pm * 100, "precision_std": ps * 100, "recall_mean": rm * 100, "recall_std": rs * 100})
    if not rows:
        logger.warning("F4: không có dữ liệu, bỏ qua.")
        return
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (task, label) in zip(axes, targets.items()):
        sub = df[df["task"] == task]
        methods_present = [m for m in METHODS if m in sub["method"].unique()]
        s = sub.set_index("method").reindex(methods_present)
        x = np.arange(len(methods_present))
        for xi, m in zip(x, methods_present):
            c = method_color(m)
            ax.errorbar(xi - 0.12, s.loc[m, "precision_mean"], yerr=s.loc[m, "precision_std"],
                        fmt="o", color=c, capsize=3, markersize=6)
            ax.errorbar(xi + 0.12, s.loc[m, "recall_mean"], yerr=s.loc[m, "recall_std"],
                        fmt="s", color=c, capsize=3, markersize=6, markerfacecolor="none")
        ax.set_xticks(x)
        ax.set_xticklabels([disp(m) for m in methods_present], rotation=25, ha="right")
        task_label = L["sentiment"] if task == "sentiment" else L["topic"]
        ax.set_title(f"{label} ({task_label}, {L['multitask']}, {MAIN_MODEL_DISPLAY})")
        lo = min((s["precision_mean"] - s["precision_std"]).min(), (s["recall_mean"] - s["recall_std"]).min())
        hi = max((s["precision_mean"] + s["precision_std"]).max(), (s["recall_mean"] + s["recall_std"]).max())
        pad = max(1.0, (hi - lo) * 0.15)
        ax.set_ylim(max(0.0, lo - pad), min(100.0, hi + pad))
    legend_handles = [
        Line2D([0], [0], marker="o", color="#555555", linestyle="", markersize=6, label=L["precision"]),
        Line2D([0], [0], marker="s", color="#555555", linestyle="", markersize=6, markerfacecolor="none", label=L["recall"]),
    ]
    axes[0].legend(handles=legend_handles, fontsize=8)
    axes[0].set_ylabel(L["pct"])
    save_figure(fig, "F4_minority_precision_recall", out_dir, df)


def fig_f5(runs: list[RunInfo], out_dir: Path, L: dict, cfg) -> None:
    for task in ("sentiment", "topic"):
        ce_group = [r for r in runs if r.arch == "multitask" and r.model == MAIN_MODEL and r.loss == "ce"]
        others = [m for m in METHODS if m != "ce"]
        best_method, best_f1 = None, -1
        for method in others:
            group = [r for r in runs if r.arch == "multitask" and r.model == MAIN_MODEL and r.loss == method]
            vals = [r.metrics_test()[task]["f1_macro"] for r in group if r.metrics_test() and task in r.metrics_test()]
            if vals and mean_std(vals)[0] > best_f1:
                best_f1, best_method = mean_std(vals)[0], method
        if not ce_group or best_method is None:
            logger.warning("F5 (%s): thiếu dữ liệu ce hoặc phương pháp tốt nhất, bỏ qua.", task)
            continue
        best_group = [r for r in runs if r.arch == "multitask" and r.model == MAIN_MODEL and r.loss == best_method]
        cms = {}
        for name, group in (("ce", ce_group), (best_method, best_group)):
            total = None
            for r in group:
                m = r.metrics_test()
                if not m or task not in m:
                    continue
                cm = np.array(m[task]["confusion_matrix"], dtype=float)
                total = cm if total is None else total + cm
            cms[name] = total
        if cms["ce"] is None or cms[best_method] is None:
            continue
        label_names = list(cfg.labels[task])
        task_label = L["sentiment"] if task == "sentiment" else L["topic"]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
        for ax, name in zip(axes, ("ce", best_method)):
            cm = cms[name]
            cm_norm = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(label_names)):
                for j in range(len(label_names)):
                    color = "white" if cm_norm[i, j] > 0.6 else "black"
                    ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=8, color=color)
            ax.set_xticks(range(len(label_names)))
            ax.set_yticks(range(len(label_names)))
            ax.set_xticklabels(label_names, rotation=25, ha="right")
            ax.set_yticklabels(label_names)
            ax.set_title(f"{disp(name)} ({task_label}, {L['multitask']}, {MAIN_MODEL_DISPLAY})")
            ax.set_xlabel(L["predicted"])
            ax.set_ylabel(L["actual"])
        df = pd.concat(
            [pd.DataFrame(cms[name]).assign(method=name) for name in ("ce", best_method)], ignore_index=True
        )
        save_figure(fig, f"F5_confusion_{task}", out_dir, df)


def fig_f6(runs: list[RunInfo], out_dir: Path, L: dict) -> None:
    rows = []
    for method in METHODS:
        if method == "logit_adjust":
            continue  # không có history (không train lại)
        group = [r for r in runs if r.arch == "multitask" and r.model == MAIN_MODEL and r.loss == method]
        for r in group:
            for h in r.history():
                scores = [h[k] for k in ("dev_macro_f1_sentiment", "dev_macro_f1_topic") if k in h]
                if not scores:
                    continue
                rows.append({"method": method, "seed": r.seed, "epoch": h["epoch"], "dev_macro_f1": sum(scores) / len(scores)})
    if not rows:
        logger.warning("F6: không có history.jsonl phù hợp, bỏ qua.")
        return
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in METHODS:
        sub = df[df["method"] == method]
        if sub.empty:
            continue
        n_seeds_method = sub["seed"].nunique()
        agg = sub.groupby("epoch")["dev_macro_f1"].agg(["mean", "std", "count"]).reset_index()
        # Chỉ vẽ tới epoch còn đủ dữ liệu của MỌI seed của phương pháp này (tránh đường học
        # bị lệch khi một seed early-stop sớm hơn các seed khác).
        agg = agg[agg["count"] == n_seeds_method].sort_values("epoch")
        agg["std"] = agg["std"].fillna(0)
        if agg.empty:
            continue
        ax.plot(agg["epoch"], agg["mean"] * 100, color=method_color(method), label=disp(method), linewidth=2, marker="o", markersize=4)
        ax.fill_between(agg["epoch"], (agg["mean"] - agg["std"]) * 100, (agg["mean"] + agg["std"]) * 100, color=method_color(method), alpha=0.15)
    ax.set_xlabel(L["epoch"])
    ax.set_ylabel(L["macro_f1_dev"])
    ax.legend(fontsize=8)
    ax.set_title(f"{L['multitask']}, {MAIN_MODEL_DISPLAY}")
    save_figure(fig, "F6_learning_curves", out_dir, df)


def fig_f7(runs: list[RunInfo], out_dir: Path, L: dict) -> None:
    rows = []
    for task in ("sentiment", "topic"):
        for method in METHODS:
            multi = {r.seed: r for r in runs if r.arch == "multitask" and r.model == MAIN_MODEL and r.loss == method}
            single = {r.seed: r for r in runs if r.arch == task and r.model == MAIN_MODEL and r.loss == method}
            common_seeds = sorted(set(multi) & set(single))
            deltas = []
            for seed in common_seeds:
                mm, sm = multi[seed].metrics_test(), single[seed].metrics_test()
                if mm and sm and task in mm and task in sm:
                    deltas.append((mm[task]["f1_macro"] - sm[task]["f1_macro"]) * 100)
            if not deltas:
                continue
            mean, std = mean_std(deltas)
            rows.append({"task": task, "method": method, "delta_pp": mean, "delta_std": std, "n_seeds": len(deltas)})
    if not rows:
        logger.warning("F7: không có đủ cặp đa nhiệm/đơn nhiệm, bỏ qua.")
        return
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, task in zip(axes, ("sentiment", "topic")):
        sub = df[df["task"] == task]
        methods_present = [m for m in METHODS if m in sub["method"].unique()]
        s = sub.set_index("method").reindex(methods_present)
        x = np.arange(len(methods_present))
        ax.bar(x, s["delta_pp"], yerr=s["delta_std"], color=[method_color(m) for m in methods_present], capsize=4)
        ax.axhline(0, color="#898781", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([disp(m) for m in methods_present], rotation=25, ha="right")
        ax.set_title(L["sentiment"] if task == "sentiment" else L["topic"])
    axes[0].set_ylabel(L["delta_f1"])
    save_figure(fig, "F7_multitask_vs_singletask", out_dir, df)


def fig_f8(runs: list[RunInfo], out_dir: Path, L: dict) -> None:
    rows = []
    for r in runs:
        if r.loss != "logit_adjust":
            continue
        p = r.run_dir / "tau_search.csv"
        if not p.exists():
            continue
        df_r = pd.read_csv(p)
        df_r["run_name"] = r.run_name
        rows.append(df_r)
    if not rows:
        logger.warning("F8: không có tau_search.csv, bỏ qua.")
        return
    df = pd.concat(rows, ignore_index=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, task in enumerate(sorted(df["task"].unique())):
        sub = df[df["task"] == task]
        agg = sub.groupby("tau")["dev_macro_f1"].mean().reset_index()
        label = L["sentiment"] if task == "sentiment" else (L["topic"] if task == "topic" else task)
        ax.plot(agg["tau"], agg["dev_macro_f1"] * 100, marker="o", markersize=3, label=label, color=list(METHOD_COLORS.values())[i])
    ax.set_xlabel(L["tau"])
    ax.set_ylabel(L["macro_f1"] + " (dev)")
    ax.legend()
    ax.set_title("Logit adjustment" if L is LABELS["en"] else "Hiệu chỉnh logit (τ dò theo dev)")
    save_figure(fig, "F8_logit_adjustment_tau", out_dir, df)


def fig_f9(runs: list[RunInfo], out_dir: Path, L: dict, phase2_losses: list[str]) -> None:
    """Chênh lệch macro-F1 so với CE (điểm %), theo mô hình, error bar theo seed
    (ghép cặp đúng seed, giống F7) - logit_adjust lấy cho MỌI mô hình có sẵn."""
    methods_order = [m for m in phase2_losses if m != "ce"] + ["logit_adjust"]  # CB, Focal, Logit adj.
    rows = []
    for model in PHASE2_MODELS:
        ce_by_seed = {r.seed: r for r in runs if r.arch == "multitask" and r.model == model and r.loss == "ce"}
        if not ce_by_seed:
            continue
        for method in methods_order:
            method_by_seed = {r.seed: r for r in runs if r.arch == "multitask" and r.model == model and r.loss == method}
            common_seeds = sorted(set(ce_by_seed) & set(method_by_seed))
            if not common_seeds:
                continue
            for task in ("sentiment", "topic"):
                deltas = []
                for seed in common_seeds:
                    mce = ce_by_seed[seed].metrics_test()
                    mm = method_by_seed[seed].metrics_test()
                    if mce and mm and task in mce and task in mm:
                        deltas.append((mm[task]["f1_macro"] - mce[task]["f1_macro"]) * 100)
                if not deltas:
                    continue
                mean, std = mean_std(deltas)
                rows.append({"model": model, "method": method, "task": task, "mean": mean, "std": std, "n_seeds": len(deltas)})
    if not rows:
        logger.warning("F9: không có dữ liệu, bỏ qua.")
        return
    df = pd.DataFrame(rows)
    models_present_all = {row["model"] for row in rows}
    if not ({"visobert-spm", "xlmr"} & models_present_all):
        logger.warning("F9: chưa có dữ liệu Giai đoạn 2 (visobert-spm/xlmr), bỏ qua (không sinh hình chỉ với phobert-v2).")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, task in zip(axes, ("sentiment", "topic")):
        sub = df[df["task"] == task]
        models_present = [m for m in PHASE2_MODELS if m in sub["model"].unique()]
        methods_present = [m for m in methods_order if m in sub["method"].unique()]
        x = np.arange(len(models_present))
        width = 0.8 / max(len(methods_present), 1)
        for i, method in enumerate(methods_present):
            s = sub[sub["method"] == method].set_index("model").reindex(models_present)
            ax.bar(x + (i - (len(methods_present) - 1) / 2) * width, s["mean"], width, yerr=s["std"],
                   label=disp(method), color=method_color(method), capsize=3)
        ax.axhline(0, color="#898781", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_DISPLAY.get(m, m) for m in models_present])
        ax.set_title(L["sentiment"] if task == "sentiment" else L["topic"])
        ax.set_ylabel(L["delta_f1_vs_ce"])
    # Chú thích đặt NGOÀI vùng vẽ (bên phải panel thứ 2).
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    save_figure(fig, "F9_phase2_models", out_dir, df)


def fig_f10(runs: list[RunInfo], out_dir: Path, L: dict, phase2_losses: list[str]) -> None:
    """Giống F3 (F1 lớp Trung lập/Khác) nhưng so 3 mô hình thay vì chỉ phobert-v2:
    trục x = phương pháp (CE/CB/Focal/Logit adj.), mỗi phương pháp có 3 điểm (1/mô
    hình, màu theo MODEL_COLORS)."""
    targets = {"sentiment": "Trung lập", "topic": "Khác"}
    losses_for_model = list(dict.fromkeys(phase2_losses + ["logit_adjust"]))
    rows = []
    for task, label in targets.items():
        for model in PHASE2_MODELS:
            for method in losses_for_model:
                group = [r for r in runs if r.arch == "multitask" and r.model == model and r.loss == method]
                vals = []
                for r in group:
                    m = r.metrics_test()
                    if m and task in m and label in m[task]["per_class_report"]:
                        vals.append(m[task]["per_class_report"][label]["f1-score"])
                if not vals:
                    continue
                mean, std = mean_std(vals)
                rows.append({"task": task, "label": label, "model": model, "method": method, "mean": mean * 100, "std": std * 100, "n": len(vals)})
    if not rows:
        logger.warning("F10: không có dữ liệu, bỏ qua.")
        return
    df = pd.DataFrame(rows)
    models_present_all = [m for m in PHASE2_MODELS if m in df["model"].unique()]
    n_models = len(models_present_all)
    offsets = {m: (i - (n_models - 1) / 2) * 0.22 for i, m in enumerate(models_present_all)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, (task, label) in zip(axes, targets.items()):
        sub = df[df["task"] == task]
        methods_present = [m for m in losses_for_model if m in sub["method"].unique()]
        x = np.arange(len(methods_present))
        for model in models_present_all:
            s = sub[sub["model"] == model].set_index("method").reindex(methods_present)
            if s["mean"].isna().all():
                continue
            ax.errorbar(x + offsets[model], s["mean"], yerr=s["std"], fmt="o", color=MODEL_COLORS.get(model, "#898781"),
                        capsize=3, markersize=6, linewidth=1.3, label=MODEL_DISPLAY.get(model, model))
        ax.set_xticks(x)
        ax.set_xticklabels([disp(m) for m in methods_present], rotation=25, ha="right")
        task_label = L["sentiment"] if task == "sentiment" else L["topic"]
        ax.set_title(f"{label} ({task_label}, {L['multitask']})")
        ax.set_ylabel("F1 (%)")
        lo = (sub["mean"] - sub["std"]).min()
        hi = (sub["mean"] + sub["std"]).max()
        pad = max(1.0, (hi - lo) * 0.15)
        ax.set_ylim(max(0.0, lo - pad), min(100.0, hi + pad))
    axes[0].legend(fontsize=8)
    save_figure(fig, "F10_minority_class_f1_by_model", out_dir, df)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs")
    parser.add_argument("--lang", choices=["vi", "en"], default="vi")
    parser.add_argument("--phase2_losses", nargs="*", default=["ce", "cb", "focal"])
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Chỉ vẽ các seed này (vd. 42 43 44).")
    parser.add_argument("--out_dir", default="paper_assets/revision/figures_auto",
                        help="Bản sửa: mặc định KHÔNG ghi vào paper_assets/figures (giữ nguyên F1-F10 cũ).")
    args = parser.parse_args()

    root = project_root()
    cfg = load_config(root / "config" / "default.yaml")
    runs_dir = root / args.runs_dir
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    L = LABELS[args.lang]

    # 'visobert' cũ (tokenizer transformers tự chuyển đổi SAI - xem docs/PROGRESS.md) bị loại
    # khỏi MỌI hình; 'visobert-spm' (SentencePiece gốc, đã sửa) thay thế hoàn toàn.
    runs = [r for r in discover_runs(runs_dir, seeds=args.seeds) if not is_baseline(r) and r.model != "visobert"]
    logger.info("Tìm thấy %d run (không tính baseline, không tính 'visobert' cũ) trong %s.", len(runs), runs_dir)

    fig_f1(root, out_dir, L)
    fig_f2(runs, out_dir, L)
    fig_f3(runs, out_dir, L)
    fig_f4(runs, out_dir, L)
    fig_f5(runs, out_dir, L, cfg)
    fig_f6(runs, out_dir, L)
    fig_f7(runs, out_dir, L)
    fig_f8(runs, out_dir, L)
    fig_f9(runs, out_dir, L, args.phase2_losses)
    fig_f10(runs, out_dir, L, args.phase2_losses)

    logger.info("Hoàn tất. Hình lưu tại %s", out_dir)


if __name__ == "__main__":
    main()
