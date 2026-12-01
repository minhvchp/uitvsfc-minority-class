"""BƯỚC 8: Bảng tổng hợp cho bài báo (readme_v1.md mục 8.2, 8.4).

Đọc các run đã `finished` trong --runs_dir (mặc định 'runs': tự bỏ qua thư mục
bắt đầu bằng `_` như `_debug`, `_data_stats`). Xuất 8 bảng (T1-T5, T7-T9) vào
paper_assets/tables/ (.csv + .md); T6 do scripts/07_significance.py sinh ra,
ở đây chỉ kiểm tra có sẵn hay chưa. Bảng nào chưa đủ dữ liệu sẽ ghi "chưa đủ dữ
liệu" thay vì báo lỗi, để chạy được cả khi mới có vài run (ví dụ debug).

Cũng sinh paper_assets/error_analysis/ (mục 8.4): câu lớp Trung lập/Khác mà CE
đoán sai còn phương pháp tốt nhất đoán đúng (và ngược lại, seed 42), kèm danh
sách câu bị MỌI phương pháp ở CẢ 3 seed đều đoán sai.

Cách chạy:
    python scripts/make_tables.py
    python scripts/make_tables.py --runs_dir runs/_debug   # tự kiểm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import yaml

from src.config import project_root
from src.evaluation.aggregate import (
    RunInfo,
    discover_runs,
    fmt_pct,
    group_by,
    is_baseline,
    mean_std,
    warn_incomplete_seeds,
    write_table,
)
from src.training.losses import LOSS_NAMES
from src.utils.logging_utils import get_logger

logger = get_logger("make_tables")

METHODS = list(LOSS_NAMES) + ["logit_adjust"]
MAIN_MODEL = "phobert-v2"
EXPECTED_SEEDS = [42, 43, 44, 45, 46]  # bản sửa (R1 a); --seeds 42 43 44 để tổng hợp bộ 3 seed cũ
# Mô hình hiển thị ở các bảng chính (T4b/T5/...): 'visobert-spm' (SentencePiece gốc, đã sửa
# lỗi tokenizer - xem docs/PROGRESS.md) thay cho 'visobert' cũ (tokenizer transformers tự
# chuyển đổi SAI). 'visobert' cũ CHỈ còn xuất hiện ở T10 (so sánh trước/sau sửa).
PHASE2_MODELS = ["phobert-v2", "visobert-spm", "xlmr"]

# Tên hiển thị cho bài báo (nhất quán với scripts/make_figures.py).
DISPLAY_NAMES = {
    "ce": "CE", "weighted_ce": "Weighted CE", "focal": "Focal",
    "cb": "CB", "oversample": "Oversampling", "logit_adjust": "Logit adj.",
}
MODEL_DISPLAY = {"phobert-v2": "PhoBERT-v2", "visobert-spm": "ViSoBERT", "visobert": "ViSoBERT (lỗi tokenizer, cũ)", "xlmr": "XLM-R"}

# Lớp thiểu số quan trọng nhất của mỗi nhiệm vụ (mục 8.4 + F3).
MINORITY_TARGETS = {"sentiment": "Trung lập", "topic": "Khác"}
MINORITY_SLUGS = {"Trung lập": "trung_lap", "Khác": "khac"}


def empty_note(out_csv: Path, out_md: Path, caption: str, reason: str) -> None:
    pd.DataFrame([{"ghi_chu": reason}]).to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_md.write_text(f"# {caption}\n\n_{reason}_\n", encoding="utf-8")
    logger.warning("%s: %s", caption, reason)


def fmt_pct_point(mean: float, digits: int = 1) -> str:
    """Giống fmt_pct nhưng cho baseline (1 lần chạy, không có std/nhiều seed):
    ghi '—' thay vì '± 0,0' để không ngụ ý có độ lệch chuẩn (mục 8.2)."""
    if mean != mean:
        return "—"
    return f"{mean * 100:.{digits}f} ± —"


# --------------------------------------------------------------------------- #
def table_t1(root: Path, out_dir: Path) -> None:
    stats_path = root / "data" / "interim" / "stats.json"
    if not stats_path.exists():
        empty_note(out_dir / "T1_data_stats.csv", out_dir / "T1_data_stats.md", "T1. Thống kê dữ liệu", "Chưa có data/interim/stats.json, hãy chạy scripts/01_prepare_data.py trước.")
        return
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    rows = []
    for split in ("train", "dev", "test"):
        if split not in stats:
            continue
        s = stats[split]
        rows.append({"split": split, "metric": "n_sentences", "value": s["n_sentences"]})
        for task in ("sentiment_distribution", "topic_distribution"):
            for label, v in s.get(task, {}).items():
                rows.append({"split": split, "metric": f"{task}:{label}", "value": f"{v['count']} ({round(v['pct'], 1)}%)"})
        lw = s.get("length_words", {})
        rows.append({"split": split, "metric": "length_words_mean", "value": round(lw.get("mean", float("nan")), 1)})
        rows.append({"split": split, "metric": "length_words_p95", "value": round(lw.get("p95", float("nan")), 1)})
        for model, sub in s.get("length_subword", {}).items():
            rows.append({"split": split, "metric": f"length_subword_{model}_pct_truncated", "value": round(sub.get("pct_truncated_at_max_length", 0.0), 2)})
    for pair, levels in stats.get("duplicates", {}).items():
        for level, v in levels.items():
            rows.append({"split": pair, "metric": f"duplicate_{level}_n_pairs", "value": v["n_pairs"]})
            rows.append({"split": pair, "metric": f"duplicate_{level}_n_sentences", "value": v["n_other_sentences_duplicated"]})
            rows.append({"split": pair, "metric": f"duplicate_{level}_n_mismatched_label", "value": v["n_mismatched_label_pairs"]})
    for split, v in stats.get("official_count_check", {}).items():
        rows.append({"split": split, "metric": "official_count_match", "value": v["match"]})
    df = pd.DataFrame(rows)
    write_table(df, out_dir / "T1_data_stats.csv", out_dir / "T1_data_stats.md", caption="T1. Thống kê dữ liệu")


def table_t2(runs: list[RunInfo], out_dir: Path) -> None:
    main_runs = [r for r in runs if not is_baseline(r)]
    if not main_runs:
        empty_note(out_dir / "T2_hyperparams_env.csv", out_dir / "T2_hyperparams_env.md", "T2. Siêu tham số và môi trường", "Chưa có run chính nào (phobert-v2/visobert/xlmr) đã finished.")
        return
    ref = main_runs[0]
    cfg = ref.config() or {}
    env = ref.env() or {}
    train_cfg = cfg.get("train", {})
    seeds_used = sorted({r.seed for r in main_runs})
    rows = [
        {"nhóm": "hyperparameter", "tên": "learning_rate", "giá trị": cfg.get("learning_rate")},
        {"nhóm": "hyperparameter", "tên": "batch_size", "giá trị": train_cfg.get("batch_size")},
        {"nhóm": "hyperparameter", "tên": "eval_batch_size", "giá trị": train_cfg.get("eval_batch_size")},
        {"nhóm": "hyperparameter", "tên": "num_epochs (tối đa)", "giá trị": train_cfg.get("num_epochs")},
        {"nhóm": "hyperparameter", "tên": "warmup_ratio", "giá trị": train_cfg.get("warmup_ratio")},
        {"nhóm": "hyperparameter", "tên": "weight_decay", "giá trị": train_cfg.get("weight_decay")},
        {"nhóm": "hyperparameter", "tên": "max_grad_norm", "giá trị": train_cfg.get("max_grad_norm")},
        {"nhóm": "hyperparameter", "tên": "dropout", "giá trị": cfg.get("dropout")},
        {"nhóm": "hyperparameter", "tên": "patience (early stopping)", "giá trị": train_cfg.get("patience")},
        {"nhóm": "hyperparameter", "tên": "max_length", "giá trị": cfg.get("max_length")},
        {"nhóm": "hyperparameter", "tên": "fp16", "giá trị": train_cfg.get("fp16")},
        {"nhóm": "hyperparameter", "tên": "scheduler", "giá trị": "linear warmup (get_linear_schedule_with_warmup)"},
        {"nhóm": "hyperparameter", "tên": "seeds", "giá trị": ", ".join(str(s) for s in seeds_used)},
        {"nhóm": "hyperparameter", "tên": "focal_gamma", "giá trị": cfg.get("loss_params", {}).get("focal_gamma")},
        {"nhóm": "hyperparameter", "tên": "cb_beta", "giá trị": cfg.get("loss_params", {}).get("cb_beta")},
        {"nhóm": "môi trường", "tên": "python", "giá trị": env.get("python_version")},
        {"nhóm": "môi trường", "tên": "torch", "giá trị": env.get("torch_version")},
        {"nhóm": "môi trường", "tên": "transformers", "giá trị": env.get("transformers_version")},
        {"nhóm": "môi trường", "tên": "GPU", "giá trị": env.get("gpu_name")},
        {"nhóm": "môi trường", "tên": "VRAM (GB)", "giá trị": env.get("gpu_vram_gb")},
        {"nhóm": "môi trường", "tên": "OS", "giá trị": env.get("os")},
    ]
    df = pd.DataFrame(rows)
    write_table(df, out_dir / "T2_hyperparams_env.csv", out_dir / "T2_hyperparams_env.md", caption="T2. Siêu tham số dùng chung và môi trường")


def _task_metric_series(runs: list[RunInfo], task: str, metric: str, split: str = "test") -> list[float]:
    out = []
    for r in runs:
        m = r.metrics_test() if split == "test" else r.metrics_dev()
        if m and task in m:
            out.append(m[task][metric])
    return out


def _logit_adjust_tau0_all_seeds(runs: list[RunInfo], task: str) -> bool:
    """True nếu run logit_adjust đơn nhiệm (arch=task) có τ=0 ở MỌI seed đã có
    (nghĩa là hậu xử lý không đổi gì so với CE cho cấu hình này - mục 12.3)."""
    group = [r for r in runs if r.arch == task and r.model == MAIN_MODEL and r.loss == "logit_adjust"]
    if not group:
        return False
    taus = []
    for r in group:
        cfg = r.config() or {}
        tau = (cfg.get("tau") or {}).get(task)
        if tau is None:
            return False
        taus.append(tau)
    return all(abs(t) < 1e-9 for t in taus)


def table_t3_or_t9(runs: list[RunInfo], baseline_runs: list[RunInfo], out_dir: Path, name: str, caption: str, excluded_idx: dict[str, set[int]] | None = None) -> None:
    rows = []
    for task in ("sentiment", "topic"):
        tau0_flag = _logit_adjust_tau0_all_seeds(runs, task)
        for loss in METHODS:
            for setting, arch in (("đa nhiệm", "multitask"), ("đơn nhiệm", task)):
                group = [r for r in runs if r.arch == arch and r.model == MAIN_MODEL and r.loss == loss]
                if not group:
                    continue
                if excluded_idx is not None:
                    acc, f1m, f1w = [], [], []
                    for r in group:
                        pred = r.predictions("test")
                        if pred is None or f"true_{task}" not in pred.columns:
                            continue
                        mask = ~pred["idx"].isin(excluded_idx.get(r.run_name, set()))
                        sub = pred[mask]
                        if sub.empty:
                            continue
                        from sklearn.metrics import accuracy_score, f1_score
                        yt, yp = sub[f"true_{task}"], sub[f"pred_{task}"]
                        acc.append(accuracy_score(yt, yp))
                        f1m.append(f1_score(yt, yp, average="macro", zero_division=0))
                        f1w.append(f1_score(yt, yp, average="weighted", zero_division=0))
                else:
                    acc = _task_metric_series(group, task, "accuracy")
                    f1m = _task_metric_series(group, task, "f1_macro")
                    f1w = _task_metric_series(group, task, "f1_weighted")
                if not acc:
                    continue
                method_label = loss
                if setting == "đơn nhiệm" and loss == "logit_adjust" and tau0_flag:
                    method_label = f"logit_adjust (τ=0 ở {len(acc)}/{len(acc)} seed)"
                rows.append({
                    "task": task, "setting": setting, "method": method_label, "n_seeds": len(acc),
                    "accuracy": fmt_pct(*mean_std(acc)), "f1_macro": fmt_pct(*mean_std(f1m)), "f1_weighted": fmt_pct(*mean_std(f1w)),
                })
        for br in [r for r in baseline_runs if r.arch == task]:
            m = br.metrics_test()
            if not m or task not in m:
                continue
            rows.append({
                "task": task, "setting": "baseline", "method": br.model, "n_seeds": 1,
                "accuracy": fmt_pct_point(m[task]["accuracy"]), "f1_macro": fmt_pct_point(m[task]["f1_macro"]),
                "f1_weighted": fmt_pct_point(m[task]["f1_weighted"]),
            })
    if not rows:
        empty_note(out_dir / f"{name}.csv", out_dir / f"{name}.md", caption, "Chưa có run Giai đoạn 1 nào (phobert-v2) đã finished trong runs_dir này.")
        return
    df = pd.DataFrame(rows)
    write_table(df, out_dir / f"{name}.csv", out_dir / f"{name}.md", bold_cols=["f1_macro"], caption=caption)
    if any("τ=0" in str(x) for x in df["method"]):
        out_md = out_dir / f"{name}.md"
        out_md.write_text(
            out_md.read_text(encoding="utf-8")
            + "\n_τ=0 ở mọi seed đã có nghĩa là dò τ theo dev không chọn giá trị nào khác 0 - "
            "`logit_adjust` đơn nhiệm cho ra kết quả giống hệt `ce` ở cấu hình đó (mục 12.3)._\n",
            encoding="utf-8",
        )


def table_t4(runs: list[RunInfo], out_dir: Path) -> None:
    rows = []
    any_tau0_note = False
    for task in ("sentiment", "topic"):
        tau0_flag = _logit_adjust_tau0_all_seeds(runs, task)
        for loss in METHODS:
            for setting, arch in (("đa nhiệm", "multitask"), ("đơn nhiệm", task)):
                group = [r for r in runs if r.arch == arch and r.model == MAIN_MODEL and r.loss == loss]
                if not group:
                    continue
                label_names = None
                per_class: dict[str, list[float]] = {}
                for r in group:
                    m = r.metrics_test()
                    if not m or task not in m:
                        continue
                    report = m[task]["per_class_report"]
                    label_names = label_names or [k for k in report if k not in ("accuracy", "macro avg", "weighted avg")]
                    for label in label_names:
                        per_class.setdefault(label, []).append(report[label]["f1-score"])
                if not per_class:
                    continue
                method_label = loss
                if setting == "đơn nhiệm" and loss == "logit_adjust" and tau0_flag:
                    method_label = f"logit_adjust (τ=0 ở {len(group)}/{len(group)} seed)"
                    any_tau0_note = True
                row = {"task": task, "setting": setting, "method": method_label, "n_seeds": len(group)}
                for label, vals in per_class.items():
                    row[f"f1_{label}"] = fmt_pct(*mean_std(vals))
                rows.append(row)
    if not rows:
        empty_note(out_dir / "T4_per_class_f1.csv", out_dir / "T4_per_class_f1.md", "T4. F1 từng lớp", "Chưa có run Giai đoạn 1 nào đã finished.")
        return
    df = pd.DataFrame(rows)
    write_table(df, out_dir / "T4_per_class_f1.csv", out_dir / "T4_per_class_f1.md", caption="T4. F1 từng lớp (mean ± std)")
    if any_tau0_note:
        out_md = out_dir / "T4_per_class_f1.md"
        out_md.write_text(
            out_md.read_text(encoding="utf-8")
            + "\n_τ=0 ở mọi seed đã có nghĩa là dò τ theo dev không chọn giá trị nào khác 0 - "
            "`logit_adjust` đơn nhiệm cho ra kết quả giống hệt `ce` ở cấu hình đó (mục 12.3)._\n",
            encoding="utf-8",
        )


def table_t4b(runs: list[RunInfo], out_dir: Path, phase2_losses: list[str]) -> None:
    """F1 từng lớp (mean ± std), CHỈ arch=multitask, qua 3 mô hình × {CE, CB, Focal,
    Logit adj.} (thứ tự cố định) - để so trực tiếp 3 mô hình, khác T4 (chỉ phobert-v2,
    đủ mọi phương pháp + đơn/đa nhiệm)."""
    losses_for_model = list(dict.fromkeys(phase2_losses + ["logit_adjust"]))
    rows = []
    for task in ("sentiment", "topic"):
        for model in PHASE2_MODELS:
            for loss in losses_for_model:
                group = [r for r in runs if r.arch == "multitask" and r.model == model and r.loss == loss]
                if not group:
                    continue
                label_names = None
                per_class: dict[str, list[float]] = {}
                for r in group:
                    m = r.metrics_test()
                    if not m or task not in m:
                        continue
                    report = m[task]["per_class_report"]
                    label_names = label_names or [k for k in report if k not in ("accuracy", "macro avg", "weighted avg")]
                    for label in label_names:
                        per_class.setdefault(label, []).append(report[label]["f1-score"])
                if not per_class:
                    continue
                row = {"task": task, "model": MODEL_DISPLAY.get(model, model), "method": loss, "n_seeds": len(group)}
                for label, vals in per_class.items():
                    row[f"f1_{label}"] = fmt_pct(*mean_std(vals))
                rows.append(row)
    if not rows:
        empty_note(out_dir / "T4b_per_class_f1_models.csv", out_dir / "T4b_per_class_f1_models.md", "T4b. F1 từng lớp theo mô hình", "Chưa có run multitask nào đã finished.")
        return
    df = pd.DataFrame(rows)
    write_table(df, out_dir / "T4b_per_class_f1_models.csv", out_dir / "T4b_per_class_f1_models.md", caption="T4b. F1 từng lớp theo mô hình (đa nhiệm, mean ± std, CE/CB/Focal/Logit adj.)")


def table_t5(runs: list[RunInfo], out_dir: Path, phase2_losses: list[str]) -> None:
    rows = []
    # logit_adjust lấy cho MỌI mô hình có sẵn (không viết cứng phobert-v2) - nếu mô hình nào
    # chưa chạy 06_posthoc_logit_adjust.py thì group rỗng, tự bỏ qua bên dưới. Thứ tự cố định
    # CE, CB, Focal, Logit adj. (theo đúng thứ tự phase2_losses + logit_adjust ở cuối).
    losses_for_model = list(dict.fromkeys(phase2_losses + ["logit_adjust"]))
    for model in PHASE2_MODELS:
        for loss in losses_for_model:
            for task in ("sentiment", "topic"):
                group = [r for r in runs if r.arch == "multitask" and r.model == model and r.loss == loss]
                if not group:
                    continue
                acc = _task_metric_series(group, task, "accuracy")
                f1m = _task_metric_series(group, task, "f1_macro")
                f1w = _task_metric_series(group, task, "f1_weighted")
                if not acc:
                    continue
                rows.append({
                    "model": MODEL_DISPLAY.get(model, model), "method": loss, "task": task, "n_seeds": len(acc),
                    "accuracy": fmt_pct(*mean_std(acc)), "f1_macro": fmt_pct(*mean_std(f1m)), "f1_weighted": fmt_pct(*mean_std(f1w)),
                })
    if not rows:
        empty_note(out_dir / "T5_phase2.csv", out_dir / "T5_phase2.md", "T5. Giai đoạn 2: mô hình x phương pháp", "Chưa chạy Giai đoạn 2 (visobert/xlmr) với đủ seed.")
        return
    df = pd.DataFrame(rows)
    write_table(df, out_dir / "T5_phase2.csv", out_dir / "T5_phase2.md", bold_cols=["f1_macro"], caption="T5. Giai đoạn 2: mô hình × phương pháp")


def table_t10(all_runs: list[RunInfo], root: Path, out_dir: Path, phase2_losses: list[str]) -> None:
    """T10. So sánh 'visobert' (tokenizer transformers tự chuyển đổi SentencePiece-BPE
    SAI, không có tokenizer.json) với 'visobert-spm' (SentencePiece gốc, ĐÃ SỬA) - xem
    docs/PROGRESS.md và docs/PROTOCOL.md. Token trung bình/câu (train, từ cache tokenize
    THẬT dùng để huấn luyện) + macro-F1 + F1 lớp thiểu số (test), theo từng phương pháp."""
    from src.config import load_config
    from src.data.tokenize_data import load_tokenized, processed_path

    cfg = load_config(root / "config" / "default.yaml")
    processed_dir = root / cfg.paths.processed_dir
    max_length = cfg.preprocess.max_length

    avg_tokens: dict[str, float] = {}
    for model in ("visobert", "visobert-spm"):
        p = processed_path(processed_dir, model, "train", max_length)
        if p.exists():
            t = load_tokenized(p)
            avg_tokens[model] = float(t["attention_mask"].sum(dim=1).float().mean().item())
        else:
            avg_tokens[model] = float("nan")

    losses_for_model = list(dict.fromkeys(phase2_losses + ["logit_adjust"]))
    rows = []
    for model in ("visobert", "visobert-spm"):
        for loss in losses_for_model:
            group = [r for r in all_runs if r.arch == "multitask" and r.model == model and r.loss == loss]
            if not group:
                continue
            at = avg_tokens.get(model, float("nan"))
            row = {
                "model": MODEL_DISPLAY.get(model, model), "method": loss, "n_seeds": len(group),
                "avg_tokens_per_sentence_train": round(at, 2) if at == at else "—",
            }
            for task in ("sentiment", "topic"):
                f1m = _task_metric_series(group, task, "f1_macro")
                row[f"macro_f1_{task}"] = fmt_pct(*mean_std(f1m))
            for task, label in MINORITY_TARGETS.items():
                vals = []
                for r in group:
                    m = r.metrics_test()
                    if m and task in m and label in m[task]["per_class_report"]:
                        vals.append(m[task]["per_class_report"][label]["f1-score"])
                row[f"f1_{MINORITY_SLUGS[label]}"] = fmt_pct(*mean_std(vals))
            rows.append(row)
    if not rows:
        empty_note(
            out_dir / "T10_visobert_tokenizer_fix.csv", out_dir / "T10_visobert_tokenizer_fix.md",
            "T10. ViSoBERT: tokenizer lỗi (cũ) vs SentencePiece gốc (đã sửa)",
            "Chưa có run multitask nào của 'visobert' và/hoặc 'visobert-spm' đã finished.",
        )
        return
    df = pd.DataFrame(rows)
    write_table(
        df, out_dir / "T10_visobert_tokenizer_fix.csv", out_dir / "T10_visobert_tokenizer_fix.md",
        caption="T10. ViSoBERT: tokenizer lỗi (cũ, transformers tự chuyển đổi) vs SentencePiece gốc (đã sửa) - đa nhiệm, mean ± std",
    )
    out_md = out_dir / "T10_visobert_tokenizer_fix.md"
    out_md.write_text(
        out_md.read_text(encoding="utf-8")
        + "\n_`avg_tokens_per_sentence_train`: số token trung bình mỗi câu trên tập train, tính "
          "từ cache tokenize THẬT đã dùng để huấn luyện (`attention_mask.sum(dim=1)`), không phải "
          "số giả định. 'visobert' (cũ) dùng `AutoTokenizer` của `transformers` (tự chuyển đổi SAI "
          "từ SentencePiece-BPE không có `tokenizer.json`); 'visobert-spm' (đã sửa) dùng trực tiếp "
          "`SentencePieceProcessor` gốc. Xem `docs/PROTOCOL.md` mục 'Sai khác so với quy trình' và "
          "`docs/PROGRESS.md` để biết chi tiết lỗi, cách phát hiện và cách sửa._\n",
        encoding="utf-8",
    )


def table_t7(runs: list[RunInfo], out_dir: Path) -> None:
    rows_raw = []
    for r in runs:
        env = r.env()
        if not env:
            continue
        rows_raw.append({"model": r.model, "duration_min": env.get("duration_sec", 0) / 60.0, "peak_vram_gb": env.get("peak_vram_gb")})
    if not rows_raw:
        empty_note(out_dir / "T7_time_vram.csv", out_dir / "T7_time_vram.md", "T7. Thời gian huấn luyện và VRAM đỉnh", "Chưa có env.json nào để đọc.")
        return
    df_raw = pd.DataFrame(rows_raw)
    rows = []
    for model, g in df_raw.groupby("model"):
        dmean, dstd = mean_std(g["duration_min"].tolist())
        vmean, vstd = mean_std([v for v in g["peak_vram_gb"].tolist() if v is not None])
        rows.append({
            "model": model, "n_run": len(g),
            "duration_min": f"{dmean:.1f} ± {dstd:.1f}" if dmean == dmean else "—",
            "peak_vram_gb": f"{vmean:.2f} ± {vstd:.2f}" if vmean == vmean else "—",
        })
    df = pd.DataFrame(rows)
    write_table(df, out_dir / "T7_time_vram.csv", out_dir / "T7_time_vram.md", caption="T7. Thời gian huấn luyện trung bình và VRAM đỉnh theo mô hình")


def table_t8(runs: list[RunInfo], out_dir: Path) -> None:
    rows = []
    for r in runs:
        m = r.metrics_test()
        if not m:
            continue
        env = r.env() or {}
        for task in ("sentiment", "topic"):
            if task not in m:
                continue
            rows.append({
                "run_name": r.run_name, "arch": r.arch, "model": r.model, "loss": r.loss, "seed": r.seed,
                "task": task, "accuracy": round(m[task]["accuracy"], 4), "f1_macro": round(m[task]["f1_macro"], 4),
                "f1_weighted": round(m[task]["f1_weighted"], 4), "duration_min": round(env.get("duration_sec", 0) / 60.0, 2),
            })
    if not rows:
        empty_note(out_dir / "T8_per_seed.csv", out_dir / "T8_per_seed.md", "T8. Bảng mức seed (phụ lục)", "Chưa có run nào đã finished.")
        return
    df = pd.DataFrame(rows).sort_values(["task", "arch", "loss", "model", "seed"])
    write_table(df, out_dir / "T8_per_seed.csv", out_dir / "T8_per_seed.md", caption="T8. Bảng mức seed (mọi run, mọi chỉ số) - phụ lục")


def load_test_overlap_excluded(root: Path, runs: list[RunInfo]) -> dict[str, set[int]]:
    path = root / "data" / "interim" / "test_overlap_ids.json"
    if not path.exists():
        return {}
    union = set(json.loads(path.read_text(encoding="utf-8")).get("union", []))
    return {r.run_name: union for r in runs}


# --------------------------------------------------------------------------- #
# Mục 8.4: phân tích lỗi trên lớp thiểu số.
def _load_predictions_grid(runs: list[RunInfo], task: str) -> dict[tuple[str, int], pd.DataFrame]:
    """-> {(loss, seed): DataFrame[idx, sentence, true, pred]} cho multitask/MAIN_MODEL."""
    grid = {}
    true_col, pred_col = f"true_{task}", f"pred_{task}"
    for r in runs:
        if r.arch != "multitask" or r.model != MAIN_MODEL:
            continue
        pred = r.predictions("test")
        if pred is None or true_col not in pred.columns or pred_col not in pred.columns:
            continue
        sub = pred[["idx", "sentence", true_col, pred_col]].rename(columns={true_col: "true", pred_col: "pred"})
        grid[(r.loss, r.seed)] = sub
    return grid


def _label_names_for(runs: list[RunInfo], task: str) -> list[str] | None:
    """predictions_test.csv lưu true_<task>/pred_<task> dạng SỐ (chỉ số nhãn),
    không phải tên nhãn - đọc danh sách tên từ config.yaml của 1 run multitask
    để tra ngược (giống cách fig_f5 dùng cfg.labels[task])."""
    for r in runs:
        if r.arch == "multitask" and r.model == MAIN_MODEL:
            cfg = r.config() or {}
            names = (cfg.get("labels") or {}).get(task)
            if names:
                return list(names)
    return None


def _best_method_for_minority(runs: list[RunInfo], task: str, label: str) -> tuple[str | None, float]:
    best_loss, best_f1 = None, -1.0
    for loss in METHODS:
        if loss == "ce":
            continue
        vals = []
        for r in runs:
            if r.arch == "multitask" and r.model == MAIN_MODEL and r.loss == loss:
                m = r.metrics_test()
                if m and task in m and label in m[task]["per_class_report"]:
                    vals.append(m[task]["per_class_report"][label]["f1-score"])
        if vals:
            mean_f1 = sum(vals) / len(vals)
            if mean_f1 > best_f1:
                best_f1, best_loss = mean_f1, loss
    return best_loss, best_f1


def error_analysis(runs: list[RunInfo], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = [
        "# Phân tích lỗi theo lớp thiểu số (readme_v1.md mục 8.4)\n\n",
        "Dựa trên `arch=multitask`, `model=phobert-v2`, tập TEST.\n\n",
        "**Lưu ý:** mọi \"phương pháp tốt nhất\" nhắc tới trong file này được chọn theo kết quả "
        "TEST (không phải dev), chỉ nhằm MÔ TẢ lỗi cụ thể để viết phần thảo luận — đây KHÔNG "
        "phải căn cứ chọn mô hình (quyết định chọn phương pháp cho Giai đoạn 2 dùng đúng DEV, "
        "xem `docs/PROTOCOL.md` mục 7).\n",
    ]
    any_data = False

    for task, label in MINORITY_TARGETS.items():
        slug = MINORITY_SLUGS[label]
        label_names = _label_names_for(runs, task)
        if not label_names or label not in label_names:
            summary.append(f"\n## {task} / {label}\n\n_Chưa có run multitask/{MAIN_MODEL} nào để đọc danh sách nhãn, bỏ qua._\n")
            continue
        label_idx = label_names.index(label)

        def decode(v) -> str:
            try:
                return label_names[int(v)]
            except (ValueError, IndexError, TypeError):
                return str(v)

        grid = _load_predictions_grid(runs, task)
        if ("ce", 42) not in grid:
            summary.append(f"\n## {task} / {label}\n\n_Chưa có run `ce` seed 42 (multitask, {MAIN_MODEL}), bỏ qua._\n")
            continue
        ref = grid[("ce", 42)]
        minority_idx = ref.loc[ref["true"] == label_idx, "idx"]
        if minority_idx.empty:
            summary.append(f"\n## {task} / {label}\n\n_Không có câu nào thuộc lớp này trong test._\n")
            continue
        any_data = True

        best_loss, best_f1 = _best_method_for_minority(runs, task, label)
        summary.append(
            f"\n## {task} / {label}\n\n"
            f"- Tổng số câu lớp **{label}** trong test: {len(minority_idx)}.\n"
            f"- **\"Phương pháp tốt nhất\" ở đây được chọn theo TEST** (F1 của đúng lớp này, "
            f"trung bình 3 seed, `arch=multitask`) — **CHỈ ĐỂ MÔ TẢ lỗi cụ thể cho phần thảo "
            f"luận, KHÔNG phải quyết định chọn mô hình** (quyết định chọn 2 phương pháp cho Giai "
            f"đoạn 2 dùng đúng DEV, xem `docs/PROTOCOL.md` mục 7 và `docs/PROGRESS.md`): "
            f"**{DISPLAY_NAMES.get(best_loss, best_loss)}**"
            + (f" (F1={best_f1 * 100:.1f}%).\n" if best_loss else " _(không xác định được)_.\n")
        )

        # (a) CE sai / best đúng và ngược lại, seed 42 (readme mục 8.4, bản gốc).
        if best_loss and (best_loss, 42) in grid:
            ce42 = grid[("ce", 42)].set_index("idx")
            best42 = grid[(best_loss, 42)].set_index("idx")
            rows_fix, rows_break = [], []
            for idx in minority_idx:
                if idx not in ce42.index or idx not in best42.index:
                    continue
                true_raw = ce42.loc[idx, "true"]
                ce_pred_raw = ce42.loc[idx, "pred"]
                best_pred_raw = best42.loc[idx, "pred"]
                sentence = ce42.loc[idx, "sentence"]
                ce_wrong = ce_pred_raw != true_raw
                best_wrong = best_pred_raw != true_raw
                row = {
                    "idx": idx, "sentence": sentence, "true": decode(true_raw),
                    "pred_ce": decode(ce_pred_raw), f"pred_{best_loss}": decode(best_pred_raw),
                }
                if ce_wrong and not best_wrong:
                    rows_fix.append(row)
                elif (not ce_wrong) and best_wrong:
                    rows_break.append(row)
            fix_path = out_dir / f"{task}_{slug}_ce_sai_{best_loss}_dung_s42.csv"
            break_path = out_dir / f"{task}_{slug}_ce_dung_{best_loss}_sai_s42.csv"
            pd.DataFrame(rows_fix).to_csv(fix_path, index=False, encoding="utf-8-sig")
            pd.DataFrame(rows_break).to_csv(break_path, index=False, encoding="utf-8-sig")
            summary.append(
                f"- Seed 42: CE sai nhưng {DISPLAY_NAMES.get(best_loss, best_loss)} đúng: "
                f"**{len(rows_fix)}** câu (`{fix_path.name}`). CE đúng nhưng "
                f"{DISPLAY_NAMES.get(best_loss, best_loss)} lại sai: **{len(rows_break)}** câu (`{break_path.name}`).\n"
            )
        else:
            summary.append("- Thiếu dữ liệu seed 42 của phương pháp tốt nhất để so với CE.\n")

        # (b) câu bị MỌI phương pháp, MỌI seed đều đoán sai.
        available = [(loss, s) for loss in METHODS for s in EXPECTED_SEEDS if (loss, s) in grid]
        n_expected = len(METHODS) * len(EXPECTED_SEEDS)
        rows_all_wrong = []
        if available:
            frames = {key: grid[key].set_index("idx") for key in available}
            for idx in minority_idx:
                wrong_everywhere = True
                sentence_val, true_val = None, None
                for key, fr in frames.items():
                    if idx not in fr.index:
                        wrong_everywhere = False
                        break
                    true_val = fr.loc[idx, "true"]
                    sentence_val = fr.loc[idx, "sentence"]
                    if fr.loc[idx, "pred"] == true_val:
                        wrong_everywhere = False
                        break
                if wrong_everywhere:
                    rows_all_wrong.append({"idx": idx, "sentence": sentence_val, "true": decode(true_val)})
        all_wrong_path = out_dir / f"{task}_{slug}_sai_moi_phuong_phap_moi_seed.csv"
        pd.DataFrame(rows_all_wrong).to_csv(all_wrong_path, index=False, encoding="utf-8-sig")
        summary.append(
            f"- Số tổ hợp (phương pháp × seed) có dữ liệu: {len(available)}/{n_expected} "
            f"({len(METHODS)} phương pháp × {len(EXPECTED_SEEDS)} seed).\n"
            f"- Số câu lớp **{label}** bị **MỌI** phương pháp × **MỌI** seed đoán sai: "
            f"**{len(rows_all_wrong)}**/{len(minority_idx)} câu (`{all_wrong_path.name}`)"
            + (" - đây là những câu khó nhất, không phương pháp xử lý mất cân bằng nào giải quyết được.\n" if rows_all_wrong else ".\n")
        )

    if not any_data:
        empty_note(out_dir / "README.csv", out_dir / "README.md", "Phân tích lỗi (mục 8.4)", "Chưa có run multitask/phobert-v2 (ce, seed 42) đã finished.")
        return
    (out_dir / "README.md").write_text("".join(summary), encoding="utf-8")
    logger.info("Đã lưu phân tích lỗi tại %s", out_dir)


def print_summary(runs: list[RunInfo]) -> None:
    main_runs = [r for r in runs if not is_baseline(r) and r.model == MAIN_MODEL]
    if not main_runs:
        print("\nTóm tắt: chưa có run Giai đoạn 1 nào để so sánh.")
        return

    def avg_primary(r: RunInfo, split: str) -> float:
        m = r.metrics_test() if split == "test" else r.metrics_dev()
        if not m:
            return float("nan")
        scores = [m[t]["f1_macro"] for t in ("sentiment", "topic") if t in m]
        return sum(scores) / len(scores) if scores else float("nan")

    by_loss_dev, by_loss_test = {}, {}
    for r in main_runs:
        by_loss_dev.setdefault(r.loss, []).append(avg_primary(r, "dev"))
        by_loss_test.setdefault(r.loss, []).append(avg_primary(r, "test"))
    best_dev = max(by_loss_dev, key=lambda k: mean_std(by_loss_dev[k])[0])
    best_test = max(by_loss_test, key=lambda k: mean_std(by_loss_test[k])[0])
    print(f"\nTóm tắt:\n  - Phương pháp tốt nhất THEO DEV: {best_dev} (macro-F1 TB={mean_std(by_loss_dev[best_dev])[0]:.4f})")
    print(f"  - Phương pháp tốt nhất theo test (chỉ để mô tả, KHÔNG dùng để quyết định): {best_test} (macro-F1 TB={mean_std(by_loss_test[best_test])[0]:.4f})")
    warnings = warn_incomplete_seeds(main_runs, EXPECTED_SEEDS)
    if warnings:
        print(f"  - Cảnh báo thiếu seed ({len(warnings)} cấu hình):")
        for w in warnings[:20]:
            print(f"      {w}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs")
    parser.add_argument("--phase2_losses", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Chỉ tổng hợp các seed này (vd. 42 43 44).")
    parser.add_argument("--out_dir", default="paper_assets/revision/tables_auto",
                        help="Bản sửa: mặc định KHÔNG ghi vào paper_assets/tables (giữ nguyên T1-T10 cũ).")
    args = parser.parse_args()

    global EXPECTED_SEEDS
    if args.seeds:
        EXPECTED_SEEDS = list(args.seeds)
    root = project_root()
    runs_dir = root / args.runs_dir
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs = discover_runs(runs_dir, seeds=args.seeds)
    baseline_runs = [r for r in all_runs if is_baseline(r)]
    # 'visobert' cũ (tokenizer transformers tự chuyển đổi SAI) bị loại khỏi MỌI bảng chính -
    # 'visobert-spm' (SentencePiece gốc, đã sửa) thay thế hoàn toàn. 'visobert' cũ chỉ còn
    # dùng ở T10 (so sánh trước/sau sửa), xem all_runs (chưa lọc) truyền riêng cho table_t10.
    main_runs = [r for r in all_runs if not is_baseline(r) and r.model != "visobert"]
    logger.info("Tìm thấy %d run (bao gồm %d baseline) trong %s.", len(all_runs), len(baseline_runs), runs_dir)

    # Phải khớp PHASE2_LOSSES thật khai báo trong scripts/run_all.py (hiện tại: ["ce", "cb",
    # "focal"]) trừ khi người dùng truyền --phase2_losses khác.
    phase2_losses = args.phase2_losses or ["ce", "cb", "focal"]

    table_t1(root, out_dir)
    table_t2(main_runs, out_dir)
    table_t3_or_t9(main_runs, baseline_runs, out_dir, "T3_main_results", "T3. Kết quả chính Giai đoạn 1")
    table_t4(main_runs, out_dir)
    table_t4b(main_runs, out_dir, phase2_losses)
    table_t5(main_runs, out_dir, phase2_losses)
    table_t10(all_runs, root, out_dir, phase2_losses)

    t6_path = out_dir / "T6_significance.csv"
    if t6_path.exists():
        logger.info("T6 đã có sẵn (do scripts/07_significance.py sinh), không tính lại.")
    else:
        logger.warning("Chưa có %s - hãy chạy scripts/07_significance.py.", t6_path)

    table_t7(main_runs, out_dir)
    table_t8(main_runs, out_dir)

    overlap_path = root / "data" / "interim" / "test_overlap_ids.json"
    if not overlap_path.exists():
        empty_note(out_dir / "T9_main_results_no_overlap.csv", out_dir / "T9_main_results_no_overlap.md", "T9. Kết quả chính trên test đã loại câu trùng với train", "Chưa có data/interim/test_overlap_ids.json, hãy chạy scripts/01_prepare_data.py trước.")
    elif not main_runs:
        empty_note(out_dir / "T9_main_results_no_overlap.csv", out_dir / "T9_main_results_no_overlap.md", "T9. Kết quả chính trên test đã loại câu trùng với train", "Chưa có run Giai đoạn 1 nào (phobert-v2) đã finished.")
    else:
        excluded = load_test_overlap_excluded(root, main_runs)
        table_t3_or_t9(main_runs, baseline_runs, out_dir, "T9_main_results_no_overlap", "T9. Kết quả chính trên test đã loại câu trùng với train", excluded_idx=excluded)

    error_analysis(main_runs, out_dir / "error_analysis")

    print_summary(main_runs)
    logger.info("Đã lưu các bảng tại %s", out_dir)


if __name__ == "__main__":
    main()
