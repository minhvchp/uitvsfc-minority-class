"""BƯỚC 9b: Kiểm tra tự động chống rò rỉ dữ liệu (readme_v1.md mục 12.4).

8 mục theo mục 12.4 + 1 mục bổ sung (9: tính lại accuracy/macro-F1 từ
predictions_test.csv, đối chiếu metrics_test.json, kể cả baseline/logit_adjust).
Mỗi mục có trạng thái OK / CẢNH BÁO / LỖI. Ghi báo cáo vào
runs/_leakage_report/report.md và report.json.

Chạy trước Giai đoạn 1 (chỉ mục 1-2 có dữ liệu, các mục còn lại tự báo "chưa có
dữ liệu"), và lại sau Giai đoạn 1 / Giai đoạn 2 (đủ dữ liệu cho tất cả 8 mục).

Cách chạy:
    python scripts/check_leakage.py
    python scripts/check_leakage.py --runs_dir runs/_debug   # tự kiểm
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score

from src.config import load_config, project_root
from src.data.stats import OFFICIAL_COUNTS, check_official_counts
from src.evaluation.aggregate import RunInfo, discover_runs, is_baseline
from src.training.losses import class_balanced_weights, inverse_freq_weights
from src.utils.hashing import compute_code_hash
from src.utils.logging_utils import get_logger

logger = get_logger("check_leakage")

OK, WARN, FAIL = "OK", "CẢNH BÁO", "LỖI"

WEIGHT_RE = re.compile(r"\[(sentiment|topic)\] Trọng số lớp \(--loss=(\w+)\): (\{.*\})\s*$")
COUNT_RE = re.compile(r"\[(sentiment|topic)\] Số lượng nhãn trên TRAIN: (\{.*\})\s*$")

ALLOWED_TO_VARY = {
    "arch", "model_name", "pretrained_name", "use_segmentation", "loss", "seed",
    "run_name", "config_hash", "debug", "init_source",
}


def _phase_groups(runs: list["RunInfo"]) -> dict[str, list["RunInfo"]]:
    """Nhóm run theo giai đoạn. 'Giai đoạn 2b' = visobert-spm (SentencePiece gốc, đã
    sửa lỗi tokenizer - xem docs/PROGRESS.md) tách riêng khỏi 'Giai đoạn 2' (visobert
    cũ/xlmr) vì khác biệt hợp lệ DUY NHẤT giữa visobert và visobert-spm là
    `tokenizer_backend` (không nằm trong config.yaml của run, nên không bị check3/check4
    coi là "sai khác tham số" - được đối chiếu riêng ở cuối check3_fair_comparison)."""
    return {
        "Giai đoạn 1 (phobert-v2)": [r for r in runs if r.model == "phobert-v2"],
        "Giai đoạn 2 (visobert/xlmr)": [r for r in runs if r.model in ("visobert", "xlmr")],
        "Giai đoạn 2b (visobert-spm, tokenizer đã sửa)": [r for r in runs if r.model == "visobert-spm"],
    }


class Check:
    def __init__(self, idx: int, name: str):
        self.idx = idx
        self.name = name
        self.status = OK
        self.details: list[str] = []

    def set(self, status: str, msg: str) -> None:
        order = {OK: 0, WARN: 1, FAIL: 2}
        if order[status] > order[self.status]:
            self.status = status
        self.details.append(msg)

    def to_dict(self) -> dict:
        return {"id": self.idx, "name": self.name, "status": self.status, "details": self.details}


# --------------------------------------------------------------------------- #
def check1_official_counts(root: Path) -> Check:
    c = Check(1, "Số câu mỗi tập khớp số liệu công bố UIT-VSFC")
    stats_path = root / "data" / "interim" / "stats.json"
    if not stats_path.exists():
        c.set(FAIL, f"Thiếu {stats_path}. Hãy chạy scripts/01_prepare_data.py trước.")
        return c
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    n_sentences = {split: stats[split]["n_sentences"] for split in ("train", "dev", "test") if split in stats}
    errors = check_official_counts(n_sentences)
    if errors:
        for e in errors:
            c.set(FAIL, e)
    else:
        c.set(OK, f"Khớp: train={OFFICIAL_COUNTS['train']}, dev={OFFICIAL_COUNTS['dev']}, test={OFFICIAL_COUNTS['test']}.")
    return c


def check2_duplicates(root: Path) -> Check:
    c = Check(2, "Số câu trùng train-dev / train-test (chính xác & chuẩn hoá mạnh)")
    stats_path = root / "data" / "interim" / "stats.json"
    if not stats_path.exists():
        c.set(FAIL, f"Thiếu {stats_path}.")
        return c
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    dup = stats.get("duplicates")
    if not dup:
        c.set(WARN, "Chưa có mục 'duplicates' trong stats.json.")
        return c
    for pair, levels in dup.items():
        for level, v in levels.items():
            c.set(
                OK,
                f"{pair} [{level}]: {v['n_pairs']} cặp, {v['n_other_sentences_duplicated']} câu trùng, "
                f"{v['n_mismatched_label_pairs']} cặp khác nhãn.",
            )
    overlap_path = root / "data" / "interim" / "test_overlap_ids.json"
    if overlap_path.exists():
        union = json.loads(overlap_path.read_text(encoding="utf-8")).get("union", [])
        c.set(OK, f"test_overlap_ids.json có {len(union)} câu test trùng với train (dùng cho bảng T9).")
    else:
        c.set(WARN, "Chưa có data/interim/test_overlap_ids.json.")
    return c


def _comparable_config(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in ALLOWED_TO_VARY}


def check3_fair_comparison(runs: list[RunInfo]) -> Check:
    c = Check(3, "So sánh công bằng: run cùng giai đoạn chỉ khác arch/model/loss/seed")
    groups = _phase_groups(runs)
    any_data = False
    for phase_name, group in groups.items():
        if not group:
            continue
        any_data = True
        configs = [(r, r.config()) for r in group]
        configs = [(r, cfg) for r, cfg in configs if cfg]
        if not configs:
            c.set(WARN, f"{phase_name}: không đọc được config.yaml của run nào.")
            continue
        # Dùng run KHÔNG phải logit_adjust làm mốc nếu có, vì run ảo logit_adjust có thêm
        # field riêng (source_run/tau/note) không nên bị coi là "sai khác tham số huấn luyện".
        trained = [(r, cfg) for r, cfg in configs if r.loss != "logit_adjust"]
        ref_run, ref_cfg = trained[0] if trained else configs[0]
        ref_comp = _comparable_config(ref_cfg)
        mismatches = []
        for r, cfg in configs:
            if r.run_name == ref_run.run_name:
                continue
            comp = _comparable_config(cfg)
            # Chỉ so các field CÓ Ở CẢ HAI bên - field chỉ logit_adjust mới có (source_run/tau/note)
            # bị bỏ qua một cách hợp lệ, không phải "sai khác tham số".
            common_keys = set(ref_comp) & set(comp)
            diff_keys = [k for k in common_keys if ref_comp[k] != comp[k]]
            if diff_keys:
                mismatches.append(f"{r.run_name} khác {ref_run.run_name} ở: {diff_keys}")
        if mismatches:
            for m in mismatches:
                c.set(FAIL, f"{phase_name}: {m}")
        else:
            c.set(OK, f"{phase_name}: {len(configs)} run, mọi tham số (ngoài arch/model/loss/seed) giống hệt nhau.")
    if not any_data:
        c.set(WARN, "Chưa có run nào (phobert-v2/visobert/xlmr) đã finished để kiểm.")

    # So CHÉO Giai đoạn 1 với Giai đoạn 2: lấy 1 run đại diện mỗi bên (ưu tiên không phải
    # logit_adjust, cùng lý do ở trên) - mọi tham số NGOÀI model/loss/seed (và các field phụ
    # thuộc model như model_name/pretrained_name/use_segmentation, đã có sẵn trong
    # ALLOWED_TO_VARY) phải giống hệt nhau, nếu không thì 2 giai đoạn không còn "công bằng"
    # để so sánh phương pháp qua các mô hình.
    phase1 = groups.get("Giai đoạn 1 (phobert-v2)", [])
    phase2 = groups.get("Giai đoạn 2 (visobert/xlmr)", [])
    if phase1 and phase2:
        p1_trained = [(r, r.config()) for r in phase1 if r.loss != "logit_adjust" and r.config()]
        p2_trained = [(r, r.config()) for r in phase2 if r.loss != "logit_adjust" and r.config()]
        if p1_trained and p2_trained:
            r1, cfg1 = p1_trained[0]
            comp1 = _comparable_config(cfg1)
            cross_mismatches = []
            for r2, cfg2 in p2_trained:
                comp2 = _comparable_config(cfg2)
                common_keys = set(comp1) & set(comp2)
                diff_keys = [k for k in common_keys if comp1[k] != comp2[k]]
                if diff_keys:
                    cross_mismatches.append(f"{r2.run_name} khác {r1.run_name} ở: {diff_keys}")
            if cross_mismatches:
                for m in cross_mismatches:
                    c.set(FAIL, f"Giai đoạn 1 vs Giai đoạn 2: {m}")
            else:
                c.set(
                    OK,
                    f"Giai đoạn 1 vs Giai đoạn 2: đối chiếu {r1.run_name} với {len(p2_trained)} run Giai đoạn 2 - "
                    "mọi tham số (ngoài model/loss/seed) giống hệt nhau.",
                )
        else:
            c.set(WARN, "Giai đoạn 1 vs Giai đoạn 2: thiếu run không phải logit_adjust để đối chiếu.")

    # Giai đoạn 2 (visobert cũ/xlmr) vs Giai đoạn 2b (visobert-spm): mọi tham số HUẤN LUYỆN
    # (ngoài model/loss/seed, config.yaml KHÔNG lưu tokenizer_backend) phải giống hệt nhau -
    # xem _phase_groups ở trên.
    phase2_grp = groups.get("Giai đoạn 2 (visobert/xlmr)", [])
    phase2b_grp = groups.get("Giai đoạn 2b (visobert-spm, tokenizer đã sửa)", [])
    if phase2_grp and phase2b_grp:
        p2_trained = [(r, r.config()) for r in phase2_grp if r.loss != "logit_adjust" and r.config()]
        p2b_trained = [(r, r.config()) for r in phase2b_grp if r.loss != "logit_adjust" and r.config()]
        if p2_trained and p2b_trained:
            r1, cfg1 = p2_trained[0]
            comp1 = _comparable_config(cfg1)
            cross_mismatches = []
            for r2, cfg2 in p2b_trained:
                comp2 = _comparable_config(cfg2)
                common_keys = set(comp1) & set(comp2)
                diff_keys = [k for k in common_keys if comp1[k] != comp2[k]]
                if diff_keys:
                    cross_mismatches.append(f"{r2.run_name} khác {r1.run_name} ở: {diff_keys}")
            if cross_mismatches:
                for m in cross_mismatches:
                    c.set(FAIL, f"Giai đoạn 2 vs Giai đoạn 2b: {m}")
            else:
                c.set(
                    OK,
                    f"Giai đoạn 2 vs Giai đoạn 2b: đối chiếu {r1.run_name} với {len(p2b_trained)} run - "
                    "mọi tham số huấn luyện (ngoài model/loss/seed) giống hệt nhau.",
                )
        else:
            c.set(WARN, "Giai đoạn 2 vs Giai đoạn 2b: thiếu run không phải logit_adjust để đối chiếu.")

        # Đối chiếu khai báo model registry (config/default.yaml): 'visobert' và 'visobert-spm'
        # phải CÙNG pretrained_name, CÙNG use_segmentation, CHỈ khác `tokenizer_backend` - đây
        # là khác biệt HỢP LỆ DUY NHẤT (nguyên nhân: lỗi tự chuyển đổi tokenizer của
        # transformers với SentencePiece-BPE không có tokenizer.json, xem docs/PROGRESS.md).
        reg_cfg = load_config(str(project_root() / "config" / "default.yaml"))
        by_name = {m["name"]: m for m in reg_cfg.models}
        old_m, new_m = by_name.get("visobert"), by_name.get("visobert-spm")
        if old_m and new_m:
            reg_diffs = [k for k in ("pretrained_name", "use_segmentation") if old_m.get(k) != new_m.get(k)]
            tb_old = old_m.get("tokenizer_backend", "transformers")
            tb_new = new_m.get("tokenizer_backend", "transformers")
            if reg_diffs:
                c.set(FAIL, f"Model registry 'visobert' vs 'visobert-spm' khác nhau NGOÀI tokenizer_backend ở: {reg_diffs}.")
            elif tb_old == tb_new:
                c.set(WARN, f"Model registry 'visobert' và 'visobert-spm' cùng tokenizer_backend ('{tb_new}') - không còn khác biệt nào giải thích việc tách 2 model.")
            else:
                c.set(
                    OK,
                    f"Model registry: 'visobert' (tokenizer_backend='{tb_old}') và 'visobert-spm' "
                    f"(tokenizer_backend='{tb_new}') CHỈ khác ở tokenizer_backend, mọi trường khác "
                    "(pretrained_name, use_segmentation) giống hệt nhau.",
                )
        else:
            c.set(WARN, "Không tìm thấy khai báo 'visobert' và/hoặc 'visobert-spm' trong config/default.yaml models.")
    return c


def check4_code_hash(runs: list[RunInfo]) -> Check:
    c = Check(4, "Đồng nhất phiên bản code (code_hash) trong mỗi giai đoạn")
    groups = _phase_groups(runs)
    any_data = False
    for phase_name, group in groups.items():
        hashes = {}
        for r in group:
            if r.code_hash:
                hashes.setdefault(r.code_hash, []).append(r.run_name)
        if not hashes:
            continue
        any_data = True
        if len(hashes) == 1:
            h, names = next(iter(hashes.items()))
            c.set(OK, f"{phase_name}: {len(names)} run, cùng code_hash={h}.")
        else:
            for h, names in hashes.items():
                c.set(WARN, f"{phase_name}: code_hash={h} ở {len(names)} run: {names[:5]}{'...' if len(names) > 5 else ''}")
    if not any_data:
        c.set(WARN, "Chưa có run nào có env.json để kiểm code_hash.")
    return c


def check5_class_weights(runs: list[RunInfo]) -> Check:
    c = Check(5, "Trọng số lớp ghi trong train.log khớp giá trị tính lại từ train")
    checked = 0
    for r in runs:
        if r.loss not in ("weighted_ce", "cb"):
            continue
        log_path = r.run_dir / "train.log"
        if not log_path.exists():
            continue
        text = log_path.read_text(encoding="utf-8", errors="replace")
        counts_by_task, weights_by_task = {}, {}
        for line in text.splitlines():
            m = COUNT_RE.search(line)
            if m:
                counts_by_task[m.group(1)] = ast.literal_eval(m.group(2))
            m = WEIGHT_RE.search(line)
            if m:
                weights_by_task[m.group(1)] = ast.literal_eval(m.group(3))
        cfg = r.config() or {}
        beta = (cfg.get("loss_params") or {}).get("cb_beta", 0.9999)
        for task, logged_w in weights_by_task.items():
            counts = counts_by_task.get(task)
            if not counts:
                continue
            label_names = list(logged_w.keys())
            counts_t = torch.tensor([counts[l] for l in label_names], dtype=torch.float)
            if r.loss == "weighted_ce":
                recomputed = inverse_freq_weights(counts_t)
            else:
                recomputed = class_balanced_weights(counts_t, beta)
            recomputed_d = dict(zip(label_names, [round(float(x), 4) for x in recomputed.tolist()]))
            checked += 1
            max_diff = max(abs(recomputed_d[l] - logged_w[l]) for l in label_names)
            if max_diff > 1e-3:
                c.set(FAIL, f"{r.run_name}/{task}: log={logged_w} vs tính lại={recomputed_d} (lệch tối đa {max_diff:.4f}).")
    if checked == 0:
        c.set(WARN, "Không có run weighted_ce/cb nào để kiểm (hoặc thiếu train.log).")
    else:
        if c.status == OK:
            c.set(OK, f"Đã đối chiếu {checked} cặp (run, nhiệm vụ) weighted_ce/cb - khớp giá trị tính lại.")
    return c


def check6_init_source(runs: list[RunInfo]) -> Check:
    c = Check(6, "Mọi run khởi tạo từ trọng số gốc trên Hugging Face")
    cfg = load_config(str(project_root() / "config" / "default.yaml"))
    model_by_name = {m["name"]: m["pretrained_name"] for m in cfg.models}
    n_ok = 0
    for r in runs:
        rc = r.config()
        if not rc:
            c.set(WARN, f"{r.run_name}: không đọc được config.yaml.")
            continue
        expected = model_by_name.get(r.model)
        init_source = rc.get("init_source")
        if expected and init_source != expected:
            c.set(FAIL, f"{r.run_name}: init_source='{init_source}' khác pretrained_name khai báo cho model '{r.model}' ('{expected}').")
        else:
            n_ok += 1
    if n_ok and c.status == OK:
        c.set(OK, f"{n_ok} run đều có init_source khớp pretrained_name đăng ký trong config.models.")
    elif n_ok == 0 and not runs:
        c.set(WARN, "Chưa có run nào để kiểm.")
    return c


def check7_predictions_test_rows(root: Path, runs: list[RunInfo]) -> Check:
    c = Check(7, "Số dòng predictions_test.csv đúng kích thước test, cùng thứ tự idx")
    test_path = root / "data" / "interim" / "test.parquet"
    if not test_path.exists():
        c.set(WARN, "Chưa có data/interim/test.parquet để biết kích thước test.")
        return c
    n_test = len(pd.read_parquet(test_path))
    checked = 0
    for r in runs:
        df = r.predictions("test")
        if df is None:
            c.set(WARN, f"{r.run_name}: thiếu predictions_test.csv.")
            continue
        checked += 1
        if len(df) != n_test:
            c.set(FAIL, f"{r.run_name}: predictions_test.csv có {len(df)} dòng, khác kích thước test ({n_test}).")
            continue
        if df["idx"].tolist() != list(range(n_test)):
            c.set(FAIL, f"{r.run_name}: cột idx không đúng thứ tự 0..{n_test - 1}.")
    if checked and c.status == OK:
        c.set(OK, f"{checked} run (kể cả baseline) có predictions_test.csv đúng {n_test} dòng, đúng thứ tự idx.")
    elif checked == 0:
        c.set(WARN, "Chưa có run nào có predictions_test.csv để kiểm.")
    return c


def check8_no_debug_in_paper_assets(root: Path) -> Check:
    c = Check(8, "Không có run _debug hay run chưa finished trong paper_assets/")
    real_runs_dir = root / "runs"
    paper_assets = root / "paper_assets"
    if not paper_assets.exists():
        c.set(WARN, "Chưa có paper_assets/ (chưa chạy make_tables.py/make_figures.py).")
        return c

    finished_real_names = {
        d.name for d in real_runs_dir.iterdir()
        if d.is_dir() and not d.name.startswith("_")
        and (d / "STATUS").exists() and (d / "STATUS").read_text(encoding="utf-8").strip() == "finished"
    } if real_runs_dir.exists() else set()

    t8_path = paper_assets / "tables" / "T8_per_seed.csv"
    if not t8_path.exists():
        c.set(WARN, "Chưa có paper_assets/tables/T8_per_seed.csv để đối chiếu run_name.")
        return c
    df = pd.read_csv(t8_path)
    if "run_name" not in df.columns:
        c.set(WARN, "T8_per_seed.csv không có cột run_name (có thể là bảng 'chưa đủ dữ liệu').")
        return c
    bad = sorted(set(df["run_name"]) - finished_real_names)
    if bad:
        c.set(
            FAIL,
            f"{len(bad)} run_name trong paper_assets/ không khớp run `finished` nào trong runs/ thật "
            f"(có thể paper_assets đã bị sinh từ --runs_dir khác, ví dụ runs/_debug): {bad[:10]}{'...' if len(bad) > 10 else ''}",
        )
    else:
        c.set(OK, f"Toàn bộ {len(set(df['run_name']))} run_name trong paper_assets/ đều là run finished trong runs/ thật.")
    return c


def check9_recompute_metrics(runs: list[RunInfo]) -> Check:
    c = Check(9, "Accuracy/macro-F1 tính lại từ predictions_test.csv khớp metrics_test.json")
    checked = 0
    for r in runs:
        pred = r.predictions("test")
        metrics = r.metrics_test()
        if pred is None or not metrics:
            continue
        for task in ("sentiment", "topic"):
            true_col, pred_col = f"true_{task}", f"pred_{task}"
            if true_col not in pred.columns or pred_col not in pred.columns or task not in metrics:
                continue
            # predictions_test.csv lưu true_<task>/pred_<task> dạng chỉ số nhãn (số nguyên),
            # CÙNG hệ ánh xạ với lúc metrics_test.json được tính (xem src/training/metrics.py::
            # compute_classification_metrics, dùng accuracy_score/f1_score không truyền `labels=`
            # - sklearn tự suy ra tập nhãn từ y_true/y_pred). Dùng đúng công thức đó để tính lại.
            y_true = pred[true_col].to_numpy()
            y_pred = pred[pred_col].to_numpy()
            acc_recomputed = float(accuracy_score(y_true, y_pred))
            f1_recomputed = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            acc_logged = float(metrics[task]["accuracy"])
            f1_logged = float(metrics[task]["f1_macro"])
            checked += 1
            diff_acc = abs(acc_recomputed - acc_logged)
            diff_f1 = abs(f1_recomputed - f1_logged)
            if diff_acc > 1e-6 or diff_f1 > 1e-6:
                c.set(
                    FAIL,
                    f"{r.run_name}/{task}: accuracy log={acc_logged:.8f} tính lại={acc_recomputed:.8f} "
                    f"(lệch {diff_acc:.2e}); f1_macro log={f1_logged:.8f} tính lại={f1_recomputed:.8f} "
                    f"(lệch {diff_f1:.2e}).",
                )
    if checked == 0:
        c.set(WARN, "Chưa có run nào có cả predictions_test.csv và metrics_test.json để kiểm.")
    elif c.status == OK:
        c.set(OK, f"Đã tính lại accuracy/macro-F1 cho {checked} cặp (run, nhiệm vụ) (kể cả baseline, logit_adjust) - khớp metrics_test.json trong sai số 1e-6.")
    return c


def check10_train_subsets(root: Path, runs_dir: Path) -> Check:
    """Bản sửa (REVISION_PLAN R3): run dùng tập con train (--undersample_ratio/--minority_fraction)
    phải có train_subset_idx.json chỉ gồm chỉ số HỢP LỆ của train (không trùng), phân bố khớp
    config.yaml, và KHÔNG câu nào trùng chính xác một câu dev/test."""
    from src.data.normalize import strong_normalize_series

    c = Check(10, "Tập con train (bản sửa) chỉ gồm câu train, không chứa câu dev/test")
    interim = root / "data" / "interim"
    tr = pd.read_parquet(interim / "train.parquet").reset_index(drop=True)
    dev = pd.read_parquet(interim / "dev.parquet"); test = pd.read_parquet(interim / "test.parquet")
    devtest = set(dev["sentence"]) | set(test["sentence"])
    dt_strong = set(strong_normalize_series(dev["sentence"])) | set(strong_normalize_series(test["sentence"]))
    tr_strong = pd.Series(strong_normalize_series(tr["sentence"]))
    n = 0
    for d in sorted(runs_dir.iterdir()):
        p = d / "train_subset_idx.json"
        if not d.is_dir() or not p.exists():
            continue
        n += 1
        idx = json.loads(p.read_text(encoding="utf-8"))["train_idx"]
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
        ts = cfg.get("train_subset") or {}
        if not idx or min(idx) < 0 or max(idx) >= len(tr) or len(set(idx)) != len(idx):
            c.set(FAIL, f"{d.name}: chỉ số tập con không hợp lệ (ngoài 0..{len(tr) - 1} hoặc trùng).")
            continue
        task = ts.get("task"); names = (cfg.get("labels") or {}).get(task, [])
        col = "sentiment_label" if task == "sentiment" else "topic_label"
        got = {names[k]: int(v) for k, v in tr.loc[idx, col].value_counts().items()}
        exp = {k: v for k, v in (ts.get("counts") or {}).items() if v}
        if got != exp:
            c.set(FAIL, f"{d.name}: phân bố nhãn tập con {got} khác config.yaml {exp}.")
        n_exact = int(tr.loc[idx, "sentence"].isin(devtest).sum())
        n_strong = int(tr_strong.loc[idx].isin(dt_strong).sum())
        if n_exact:
            c.set(FAIL, f"{d.name}: {n_exact} câu tập con trùng CHÍNH XÁC câu dev/test.")
        else:
            c.set(OK, f"{d.name}: {len(idx)} câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test "
                      f"({n_strong} câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).")
    if n == 0:
        c.set(WARN, "Chưa có run nào dùng tập con train (chưa có dữ liệu).")
    return c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs")
    parser.add_argument("--out_dir", default="runs/_leakage_report",
                        help="Bản sửa: hàng đợi ghi vào paper_assets/revision/leakage_<queue> để không ghi đè báo cáo cũ.")
    args = parser.parse_args()

    root = project_root()
    runs_dir = root / args.runs_dir
    all_runs = discover_runs(runs_dir)
    main_runs = [r for r in all_runs if not is_baseline(r)]

    checks = [
        check1_official_counts(root),
        check2_duplicates(root),
        check3_fair_comparison(main_runs),
        check4_code_hash(main_runs),
        check5_class_weights(main_runs),
        check6_init_source(main_runs),
        check7_predictions_test_rows(root, all_runs),
        check8_no_debug_in_paper_assets(root),
        check9_recompute_metrics(all_runs),
        check10_train_subsets(root, runs_dir),
    ]

    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    overall = OK
    order = {OK: 0, WARN: 1, FAIL: 2}
    for c in checks:
        if order[c.status] > order[overall]:
            overall = c.status
        logger.info("[%s] %d. %s", c.status, c.idx, c.name)
        for d in c.details:
            logger.info("    - %s", d)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir),
        "code_hash": compute_code_hash(root),
        "overall_status": overall,
        "checks": [c.to_dict() for c in checks],
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# Báo cáo chống rò rỉ dữ liệu\n", f"Sinh lúc: {report['generated_at']}  \n", f"runs_dir: `{report['runs_dir']}`  \n", f"code_hash: `{report['code_hash']}`  \n", f"**Trạng thái tổng quát: {overall}**\n"]
    for c in checks:
        lines.append(f"\n## {c.idx}. {c.name} — {c.status}\n")
        for d in c.details:
            lines.append(f"- {d}\n")
    (out_dir / "report.md").write_text("".join(lines), encoding="utf-8")

    logger.info("Trạng thái tổng quát: %s. Báo cáo: %s", overall, out_dir)
    if overall == FAIL:
        sys.exit(1)


if __name__ == "__main__":
    main()
