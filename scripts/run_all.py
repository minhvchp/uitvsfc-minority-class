"""BƯỚC 5: Chạy toàn bộ danh sách thí nghiệm Giai đoạn 1 hoặc Giai đoạn 2
(readme_v1.md mục 4.5, Bước 5), gọi `04_train_model.py` qua subprocess cho mỗi
run để một run lỗi không làm sập cả loạt (mục 5 nguyên tắc).

Danh sách thí nghiệm khai báo bằng Python thuần ngay dưới đây, dễ đọc/sửa.

Cách chạy:
    python scripts/run_all.py --phase 1 --dry_run      # xem danh sách + trạng thái, không chạy gì
    python scripts/run_all.py --phase 1                # chạy thật Giai đoạn 1 (45 run)
    python scripts/run_all.py --phase 1 --only focal    # chỉ các run có "focal" trong tên
    python scripts/run_all.py --phase 2                 # Giai đoạn 2 (phải điền PHASE2_LOSSES trước)

Run nào đã `finished` và `config_hash` khớp -> tự bỏ qua (do chính 04_train_model.py
quyết định, run_all.py không cần tự xử lý). Run dở dang -> tự resume. Run lỗi ->
ghi log, chạy tiếp run sau. Trạng thái tổng hợp ghi vào runs/runs_index.csv
(mục 6.2) và runs/run_all_<timestamp>.log (mục 6.3).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.config import load_config, project_root, resolve_model
from src.training.losses import LOSS_NAMES
from src.training.run_config import build_run_config, build_run_name
from src.utils.hashing import compute_code_hash, compute_config_hash
from src.utils.logging_utils import attach_run_file_handler, get_logger

logger = get_logger("run_all")

# --- Danh sách thí nghiệm (readme_v1.md mục 4.5) --------------------------- #
PHASE1 = [
    (arch, "phobert-v2", loss)
    for loss in ["ce", "weighted_ce", "focal", "cb", "oversample"]
    for arch in ["multitask", "sentiment", "topic"]
]
PHASE2_MODELS = ["visobert-spm", "xlmr"]  # "visobert" (cũ) đổi thành "visobert-spm": transformers
# tự chuyển đổi SAI tokenizer SentencePiece-BPE của uitnlp/visobert (không có tokenizer.json),
# làm tách token vụn hơn hẳn (24,16 token/câu, loss MLM thực nghiệm 6,05) so với tokenize bằng
# chính SentencePieceProcessor gốc (14,48 token/câu, loss MLM 1,47 - thấp hơn 75,6%). "visobert"
# GIỮ NGUYÊN làm đối chứng (không xoá, xem T10), không chạy lại trong PHASE2_MODELS nữa.
PHASE2_LOSSES = ["ce", "cb", "focal"]  # 2 phương pháp HUẤN LUYỆN tốt nhất theo dev macro-F1 TB
# 3 seed (multitask/phobert-v2, Giai đoạn 1), chọn trong {weighted_ce, focal, cb, oversample}
# (KHÔNG tính logit_adjust — xem lý do dưới): cb=0.8452, focal=0.8409 (weighted_ce=0.8393,
# oversample=0.8325; ce đối chứng=0.8451). logit_adjust KHÔNG phải loss huấn luyện (không nằm
# trong LOSS_NAMES, không thể truyền cho --loss) — nó là hậu xử lý trên logits của run `ce`
# (06_posthoc_logit_adjust.py), nên KHÔNG tranh suất chọn ở đây mà LUÔN được áp dụng tự động
# lên MỌI run `ce` đã có (mọi mô hình). Chạy --phase 2 xong (ce, cb, focal) rồi chạy lại
# 06_posthoc_logit_adjust.py là tự có logit_adjust cho visobert/xlmr. Sửa ngày 2026-10-22 —
# xem "Sai khác so với quy trình" trong docs/PROTOCOL.md và docs/PROGRESS.md mục "Bước 10".
SEEDS = [42, 43, 44, 45, 46]  # bản sửa (REVISION_PLAN R1 a): seed 45-46 trên RTX 3090; --seeds 42 43 44 để giữ bộ cũ

RUNS_INDEX_FIELDS = [
    "run_name", "phase", "arch", "model", "loss", "seed", "status",
    "start_time", "end_time", "duration_min", "best_epoch", "dev_macro_f1",
    "test_macro_f1_sent", "test_macro_f1_topic", "code_hash", "error_message",
]


def build_run_list(phase: int, seeds: list[int] | None = None) -> list[tuple[str, str, str, int]]:
    seeds = seeds or SEEDS
    if phase == 1:
        combos = PHASE1
    elif phase == 2:
        invalid = [l for l in PHASE2_LOSSES if l not in LOSS_NAMES]
        if invalid:
            raise ValueError(
                f"PHASE2_LOSSES chưa được điền đúng (còn placeholder {invalid}). "
                f"Theo Bước 10: chạy xong Giai đoạn 1, chọn 2 phương pháp tốt nhất THEO DEV, "
                f"rồi sửa PHASE2_LOSSES trong scripts/run_all.py trước khi chạy --phase 2."
            )
        combos = [(arch, model, loss) for model in PHASE2_MODELS for loss in PHASE2_LOSSES for arch in ["multitask"]]
    else:
        raise ValueError(f"--phase phải là 1 hoặc 2, nhận {phase}")
    return [(arch, model, loss, seed) for (arch, model, loss) in combos for seed in seeds]


def read_run_identity(run_dir: Path) -> dict:
    """Đọc trạng thái hiện có của một run (không tốn kém - chỉ đọc vài file nhỏ)."""
    info = {"exists": run_dir.exists(), "status": None, "config_hash": None, "code_hash": None}
    status_path = run_dir / "STATUS"
    config_path = run_dir / "config.yaml"
    env_path = run_dir / "env.json"
    metrics_test_path = run_dir / "metrics_test.json"
    if status_path.exists():
        info["status"] = status_path.read_text(encoding="utf-8").strip()
    if config_path.exists():
        try:
            info["config_hash"] = yaml.safe_load(config_path.read_text(encoding="utf-8")).get("config_hash")
        except Exception:
            pass
    if env_path.exists():
        try:
            info["code_hash"] = json.loads(env_path.read_text(encoding="utf-8")).get("code_hash")
        except Exception:
            pass
    info["metrics_test_exists"] = metrics_test_path.exists()
    return info


def decide(info: dict, expected_hash: str) -> str:
    if not info["exists"]:
        return "run"
    if info["status"] == "finished" and info["metrics_test_exists"]:
        return "skip" if info["config_hash"] == expected_hash else "conflict"
    return "resume_or_run"


def read_run_metrics(run_dir: Path) -> dict:
    out = {"best_epoch": "", "dev_macro_f1": "", "test_macro_f1_sent": "", "test_macro_f1_topic": ""}
    dev_path = run_dir / "metrics_dev.json"
    test_path = run_dir / "metrics_test.json"
    if dev_path.exists():
        try:
            dev = json.loads(dev_path.read_text(encoding="utf-8"))
            out["best_epoch"] = dev.get("best_epoch", "")
            scores = [m["f1_macro"] for k, m in dev.items() if k in ("sentiment", "topic")]
            if scores:
                out["dev_macro_f1"] = round(sum(scores) / len(scores), 4)
        except Exception:
            pass
    if test_path.exists():
        try:
            test = json.loads(test_path.read_text(encoding="utf-8"))
            if "sentiment" in test:
                out["test_macro_f1_sent"] = round(test["sentiment"]["f1_macro"], 4)
            if "topic" in test:
                out["test_macro_f1_topic"] = round(test["topic"]["f1_macro"], 4)
        except Exception:
            pass
    return out


def load_runs_index(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    import csv

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return {row["run_name"]: row for row in csv.DictReader(f)}


def save_runs_index(path: Path, rows: dict[str, dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_INDEX_FIELDS)
        writer.writeheader()
        for row in rows.values():
            writer.writerow({k: row.get(k, "") for k in RUNS_INDEX_FIELDS})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--phase", type=int, choices=[1, 2], required=True)
    parser.add_argument("--dry_run", action="store_true", help="Chỉ in danh sách run và trạng thái, không chạy gì.")
    parser.add_argument("--only", default=None, help="Chỉ chạy run có chuỗi này trong tên.")
    parser.add_argument(
        "--debug", action="store_true",
        help="Chuyển --debug xuống từng run (runs/_debug), dùng để tự kiểm run_all.py chạy trọn trước khi chạy thật.",
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Mặc định SEEDS (42-46).")
    args = parser.parse_args()

    root = project_root()
    cfg = load_config(args.config)

    try:
        run_list = build_run_list(args.phase, args.seeds)
    except ValueError as exc:
        logger.error(str(exc))
        sys.exit(1)

    if args.only:
        run_list = [r for r in run_list if args.only in build_run_name(r[0], r[1], r[2], r[3])]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = root / "runs" / f"run_all_{timestamp}.log"
    attach_run_file_handler(log_path)

    current_code_hash = compute_code_hash(root)
    logger.info(
        "run_all.py --phase %d%s | %d run | code_hash hiện tại=%s",
        args.phase, " --dry_run" if args.dry_run else "", len(run_list), current_code_hash,
    )

    runs_index_path = root / "runs" / "runs_index.csv"
    runs_index = load_runs_index(runs_index_path)

    counts = {"skip": 0, "run": 0, "resume_or_run": 0, "conflict": 0}
    t_start_all = time.time()

    for arch, model_name, loss_name, seed in run_list:
        try:
            model_cfg = resolve_model(cfg, model_name)
        except ValueError as exc:
            logger.error(str(exc))
            continue

        lr = cfg.train.learning_rate
        max_length = cfg.preprocess.max_length
        run_name = build_run_name(arch, model_name, loss_name, seed, lr=None)
        run_config = {"run_name": run_name, **build_run_config(cfg, arch, model_name, model_cfg, loss_name, seed, lr, max_length, debug=args.debug)}
        expected_hash = compute_config_hash(run_config)
        run_config["config_hash"] = expected_hash

        run_dir = (root / "runs" / "_debug" / run_name) if args.debug else (root / "runs" / run_name)
        identity = read_run_identity(run_dir)
        decision = decide(identity, expected_hash)
        counts[decision] = counts.get(decision, 0) + 1

        code_warn = ""
        if identity["code_hash"] and identity["code_hash"] != current_code_hash:
            code_warn = f" | CẢNH BÁO: code_hash cũ={identity['code_hash']} khác hiện tại={current_code_hash} (kết quả có thể không phản ánh code mới nhất)"

        logger.info("[%s] %s -> %s%s", decision, run_name, identity["status"] or "(chưa có)", code_warn)

        if args.dry_run:
            continue

        cmd = [
            sys.executable, str(root / "scripts" / "04_train_model.py"),
            "--arch", arch, "--model", model_name, "--loss", loss_name, "--seed", str(seed),
        ]
        if args.debug:
            cmd.append("--debug")
        start_iso = datetime.now(timezone.utc).isoformat()
        t0 = time.time()
        try:
            result = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001 - một run lỗi không được làm sập cả loạt
            logger.exception("Không gọi được subprocess cho run '%s'.", run_name)
            result = None
        t1 = time.time()
        end_iso = datetime.now(timezone.utc).isoformat()

        error_message = ""
        if result is None:
            status = "failed"
            error_message = "Không gọi được subprocess (xem traceback trong log này)."
        elif result.returncode != 0:
            status = "failed"
            tail = (result.stderr or result.stdout or "").strip().splitlines()[-20:]
            error_message = " | ".join(tail)[:2000]
            logger.error("[LỖI] %s (exit=%d). %d dòng cuối stderr:\n%s", run_name, result.returncode, len(tail), "\n".join(tail))
        else:
            status_path = run_dir / "STATUS"
            status = status_path.read_text(encoding="utf-8").strip() if status_path.exists() else "finished"
            logger.info("[OK] %s (%.1f phút)", run_name, (t1 - t0) / 60)

        if args.debug:
            # Run debug chỉ để tự kiểm run_all.py, không đưa vào runs_index.csv thật
            # (giống quy ước make_tables.py/make_figures.py bỏ qua runs/_debug/, mục 8.2).
            continue

        metrics = read_run_metrics(run_dir)
        env_path = run_dir / "env.json"
        code_hash_final = current_code_hash
        if env_path.exists():
            try:
                code_hash_final = json.loads(env_path.read_text(encoding="utf-8")).get("code_hash", current_code_hash)
            except Exception:
                pass

        runs_index[run_name] = {
            "run_name": run_name, "phase": args.phase, "arch": arch, "model": model_name,
            "loss": loss_name, "seed": seed, "status": status,
            "start_time": start_iso, "end_time": end_iso, "duration_min": round((t1 - t0) / 60, 2),
            "code_hash": code_hash_final, "error_message": error_message, **metrics,
        }
        save_runs_index(runs_index_path, runs_index)

    total_min = (time.time() - t_start_all) / 60
    logger.info(
        "Xong. Tổng %d run | bỏ qua=%d | chạy mới=%d | resume/chạy=%d | xung đột cấu hình=%d | tổng thời gian=%.1f phút",
        len(run_list), counts.get("skip", 0), counts.get("run", 0), counts.get("resume_or_run", 0),
        counts.get("conflict", 0), total_min,
    )
    if args.dry_run:
        print(f"\n(dry_run) {len(run_list)} run cho Giai đoạn {args.phase}. Chi tiết: {log_path}")


if __name__ == "__main__":
    main()
