"""R3 (REVISION_PLAN): chạy các hàng đợi thí nghiệm bổ sung, gọi 04_train_model.py qua subprocess
(1 run lỗi không làm dừng cả hàng đợi). Người dùng tự chạy qua scripts/queues/Q*.ps1.

Hàng đợi (docs/PROTOCOL_REVISION.md):
  Q1_A (32): R0.4 hw3090 (multitask/phobert-v2/ce s42, multitask/xlmr/ce s42) + seed 45, 46 cho
             PhoBERT-v2 3 setting × 5 loss.
  Q1_B (18): seed 45, 46 cho XLM-R, ViSoBERT-spm × {ce, cb, focal} (đa nhiệm) + dò lr {1e-5, 3e-5, 5e-5}
             (đa nhiệm, CE, seed 42) cho XLM-R, ViSoBERT-spm.
  Q2_A (15): PhoBERT-v2 đa nhiệm, seed 42-44: focal γ ∈ {0.5, 1, 3}; CB β ∈ {0.999, 0.99999}.
  Q2_B (24): PhoBERT-v2 đơn nhiệm (sentiment, topic), CE, seed 42-44: undersample 1:1, 3:1; minority 25%, 50%.
  Q3 (động): theo R1 e-f, TÍNH từ dev của Q1_B/Q2_A (phải xong trước):
             lr tốt nhất ≠ 2e-5 -> CE + CB ở lr đó, seed 42-46; γ/β tốt nhất ≠ mặc định -> seed 45, 46.

Run đã finished -> bỏ qua (04 tự kiểm config_hash; khác cấu hình -> 04 từ chối, không ghi đè).
Log: runs/queue_<Q>_<UTC>.log; chỉ mục riêng runs/runs_index_<Q>.csv (không đụng runs_index.csv cũ).

Cách chạy:
    python scripts/run_queue.py --queue Q1_A --dry_run
    python scripts/run_queue.py --queue Q1_A
    python scripts/run_queue.py --queue Q1_A --debug          # chạy --debug (runs/_debug) để tự kiểm
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, project_root
from src.training.run_config import build_run_name, build_suffixes
from src.utils.hashing import compute_code_hash
from src.utils.logging_utils import attach_run_file_handler, get_logger

logger = get_logger("run_queue")
PH_LOSSES = ["ce", "weighted_ce", "focal", "cb", "oversample"]
P2_MODELS = ["xlmr", "visobert-spm"]
LR_GRID = [1e-5, 3e-5, 5e-5]
GAMMAS = [0.5, 1.0, 3.0]
BETAS = [0.999, 0.99999]
DEFAULT_LR, DEFAULT_GAMMA, DEFAULT_BETA = 2e-5, 2.0, 0.9999
# Ước lượng phút/run trên RTX 4060 (audit/run_time_by_config.csv); 3090 ≈ 60% (REVISION_PLAN R3).
MIN_4060 = {("phobert-v2", "multitask"): 21.4, ("phobert-v2", "sentiment"): 20.6, ("phobert-v2", "topic"): 16.5,
            ("xlmr", "multitask"): 28.0, ("visobert-spm", "multitask"): 17.6}


def spec(arch, model, loss, seed, **kw):
    return {"arch": arch, "model": model, "loss": loss, "seed": seed, **kw}


def run_name_of(s):
    return build_run_name(s["arch"], s["model"], s["loss"], s["seed"], s.get("lr"),
                          build_suffixes(s.get("focal_gamma"), s.get("cb_beta"), s.get("undersample_ratio"),
                                         s.get("minority_fraction"), s.get("run_suffix")))


def cmd_of(s, root, debug):
    c = [sys.executable, str(root / "scripts" / "04_train_model.py"), "--arch", s["arch"], "--model", s["model"],
         "--loss", s["loss"], "--seed", str(s["seed"])]
    for k in ("lr", "focal_gamma", "cb_beta", "undersample_ratio", "minority_fraction", "run_suffix"):
        if s.get(k) is not None:
            c += [f"--{k}", str(s[k])]
    if s.get("undersample_ratio") is not None or s.get("minority_fraction") is not None:
        c += ["--data_seed", "2026"]
    if debug:
        c.append("--debug")
    return c


def dev_score(run_dir: Path):
    p = run_dir / "metrics_dev.json"
    if not (run_dir / "STATUS").exists() or (run_dir / "STATUS").read_text(encoding="utf-8").strip() != "finished" or not p.exists():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    return sum(m[t]["f1_macro"] for t in ("sentiment", "topic")) / 2


def queue_q3(runs_root: Path) -> tuple[list[dict], list[str]]:
    out, notes = [], []
    for model in P2_MODELS:
        cand = {DEFAULT_LR: dev_score(runs_root / f"multitask__{model}__ce__s42")}
        for lr in LR_GRID:
            cand[lr] = dev_score(runs_root / run_name_of(spec("multitask", model, "ce", 42, lr=lr)))
        if any(v is None for v in cand.values()):
            raise RuntimeError(f"Q3: chưa đủ run dò lr cho {model} (cần Q1_B xong): {cand}")
        best = sorted(cand, key=lambda x: (-round(cand[x], 10), x))[0]  # hoà -> lr nhỏ hơn
        notes.append(f"{model}: dev TB 2 task theo lr " + ", ".join(f"{k:g}={v:.4f}" for k, v in sorted(cand.items())) + f" -> lr tốt nhất {best:g}")
        if best != DEFAULT_LR:
            out += [spec("multitask", model, loss, s, lr=best) for loss in ("ce", "cb") for s in (42, 43, 44, 45, 46)]
    for param, grid, default, loss, key in (("γ", GAMMAS, DEFAULT_GAMMA, "focal", "focal_gamma"), ("β", BETAS, DEFAULT_BETA, "cb", "cb_beta")):
        scores = {}
        for v in grid + [default]:
            vals = [dev_score(runs_root / (f"multitask__phobert-v2__{loss}__s{s}" if v == default else run_name_of(spec("multitask", "phobert-v2", loss, s, **{key: v}))))
                    for s in (42, 43, 44)]
            if any(x is None for x in vals):
                raise RuntimeError(f"Q3: chưa đủ run lưới {param} (cần Q2_A xong): {param}={v}")
            scores[v] = sum(vals) / 3
        best = sorted(scores, key=lambda x: (-round(scores[x], 10), x != default))[0]  # hoà -> mặc định
        notes.append(f"PhoBERT MT {loss}: dev TB (2 task, 3 seed) theo {param} " + ", ".join(f"{k:g}={v:.4f}" for k, v in sorted(scores.items())) + f" -> tốt nhất {best:g}")
        if best != default:
            out += [spec("multitask", "phobert-v2", loss, s, **{key: best}) for s in (45, 46)]
    return out, notes


# Q5 (PROTOCOL_REVISION, Sai khác 2026-11-30 22:33): phút/run đo trên RTX 3090 (TB run s45-46 + __hw3090 đã có, chạy 2 hàng đợi song song).
MIN_3090 = {("phobert-v2", "multitask", "weighted_ce"): 8.5, ("phobert-v2", "multitask", "oversample"): 9.0,
            ("phobert-v2", "sentiment", "weighted_ce"): 10.5, ("phobert-v2", "sentiment", "focal"): 6.9, ("phobert-v2", "sentiment", "cb"): 8.4,
            ("phobert-v2", "sentiment", "oversample"): 5.4, ("phobert-v2", "topic", "weighted_ce"): 8.9, ("phobert-v2", "topic", "focal"): 6.9,
            ("phobert-v2", "topic", "cb"): 6.9, ("phobert-v2", "topic", "oversample"): 8.4,
            ("xlmr", "multitask", "ce"): 9.3, ("xlmr", "multitask", "focal"): 13.3, ("xlmr", "multitask", "cb"): 11.3,
            ("visobert-spm", "multitask", "ce"): 7.6, ("visobert-spm", "multitask", "focal"): 7.2, ("visobert-spm", "multitask", "cb"): 7.5}


def queue_q5_all() -> list[dict]:
    """47 run __hw3090 (seed 42-44, cấu hình chính, lr/γ/β mặc định) còn thiếu để mọi cấu hình chính có s42-44 trên RTX 3090."""
    hw = {"run_suffix": "hw3090"}; S = (42, 43, 44)
    q = [spec("multitask", "phobert-v2", l, s, **hw) for l in ("weighted_ce", "oversample") for s in S]
    q += [spec(t, "phobert-v2", l, s, **hw) for t in ("sentiment", "topic") for l in ("weighted_ce", "focal", "cb", "oversample") for s in S]
    q += [spec("multitask", "xlmr", "ce", s, **hw) for s in (43, 44)]  # xlmr ce s42__hw3090 đã có (Q1_A)
    q += [spec("multitask", "xlmr", l, s, **hw) for l in ("focal", "cb") for s in S]
    q += [spec("multitask", "visobert-spm", l, s, **hw) for l in ("ce", "focal", "cb") for s in S]
    assert len(q) == 47 and len({run_name_of(s) for s in q}) == 47, len(q)
    return q


def queue_q5(part: str) -> list[dict]:
    """Chia 47 run thành Q5_A / Q5_B cân thời gian: LPT tất định (run dài trước vào hàng nhẹ hơn; hoà -> A), giữ thứ tự gốc trong mỗi hàng."""
    allq = queue_q5_all()
    dur = lambda s: MIN_3090[(s["model"], s["arch"], s["loss"])]
    load, side = {"A": 0.0, "B": 0.0}, {}
    for i in sorted(range(len(allq)), key=lambda i: (-dur(allq[i]), run_name_of(allq[i]))):
        k = "A" if load["A"] <= load["B"] else "B"
        side[i] = k; load[k] += dur(allq[i])
    return [s for i, s in enumerate(allq) if side[i] == part]


def build_queue(name: str, runs_root: Path):
    notes = []
    if name == "Q1_A":
        q = [spec("multitask", "phobert-v2", "ce", 42, run_suffix="hw3090"), spec("multitask", "xlmr", "ce", 42, run_suffix="hw3090")]
        q += [spec(a, "phobert-v2", l, s) for s in (45, 46) for a in ("multitask", "sentiment", "topic") for l in PH_LOSSES]
    elif name == "Q1_B":
        q = [spec("multitask", m, l, s) for s in (45, 46) for m in P2_MODELS for l in ("ce", "cb", "focal")]
        q += [spec("multitask", m, "ce", 42, lr=lr) for m in P2_MODELS for lr in LR_GRID]
    elif name == "Q2_A":
        q = [spec("multitask", "phobert-v2", "focal", s, focal_gamma=g) for g in GAMMAS for s in (42, 43, 44)]
        q += [spec("multitask", "phobert-v2", "cb", s, cb_beta=b) for b in BETAS for s in (42, 43, 44)]
    elif name == "Q2_B":
        q = [spec(t, "phobert-v2", "ce", s, **kw) for t in ("sentiment", "topic")
             for kw in ({"undersample_ratio": 1}, {"undersample_ratio": 3}, {"minority_fraction": 0.25}, {"minority_fraction": 0.5})
             for s in (42, 43, 44)]
    elif name == "Q3":
        q, notes = queue_q3(runs_root)
    elif name == "Q4":  # đối chứng cùng phần cứng (PROTOCOL_REVISION, Sai khác 2026-11-29 12:56); config mặc định, chỉ thêm hậu tố __hw3090
        hw = {"run_suffix": "hw3090"}
        q = [spec(t, "phobert-v2", "ce", s, **hw) for t in ("sentiment", "topic") for s in (42, 43, 44)]
        q += [spec("multitask", "phobert-v2", "ce", s, **hw) for s in (43, 44)]  # s42__hw3090 đã có (Q1_A)
        q += [spec("multitask", "phobert-v2", l, s, **hw) for l in ("focal", "cb") for s in (42, 43, 44)]  # γ = 2, β = 0.9999 mặc định
    elif name in ("Q5_A", "Q5_B"):  # kết quả chính đồng nhất RTX 3090 (Sai khác 2026-11-30 22:33)
        q = queue_q5(name[-1])
    else:
        raise ValueError(name)
    return q, notes


FIELDS = ["run_name", "queue", "arch", "model", "loss", "seed", "extra", "status", "start_time", "end_time", "duration_min",
          "best_epoch", "dev_macro_f1", "test_macro_f1_sent", "test_macro_f1_topic", "code_hash", "error_message"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True, choices=["Q1_A", "Q1_B", "Q2_A", "Q2_B", "Q3", "Q4", "Q5_A", "Q5_B"])
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--debug", action="store_true", help="Chuyển --debug xuống 04 (runs/_debug) để tự kiểm.")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    root = project_root()
    runs_root = root / "runs" / ("_debug" if a.debug else "")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attach_run_file_handler(root / "runs" / f"queue_{a.queue}{'_debug' if a.debug else ''}_{ts}.log")
    try:
        q, notes = build_queue(a.queue, root / "runs")
    except RuntimeError as exc:
        logger.error(str(exc))
        sys.exit(2)
    for n in notes:
        logger.info("[Q3 quy tắc] %s", n)
    if a.only:
        q = [s for s in q if a.only in run_name_of(s)]
    code_hash = compute_code_hash(root)
    if a.queue.startswith("Q5"):
        eta = sum(MIN_3090[(s["model"], s["arch"], s["loss"])] * (1 if not a.debug else 0.02) for s in q)
        how = "phút đo trên RTX 3090, 2 hàng đợi song song"
    else:
        eta = sum(MIN_4060[(s["model"], s["arch"])] * (0.6 if not a.debug else 0.02) for s in q)
        how = "60% thời gian RTX 4060, chạy 1 mình GPU"
    logger.info("Hàng đợi %s%s: %d run | code_hash=%s | ước lượng ~%.1f giờ (%s)",
                a.queue, " --dry_run" if a.dry_run else "", len(q), code_hash, eta / 60, how)
    counts = {}
    for s in q:
        name = run_name_of(s)
        d = runs_root / name
        st = (d / "STATUS").read_text(encoding="utf-8").strip() if (d / "STATUS").exists() else None
        dec = "skip" if st == "finished" and (d / "metrics_test.json").exists() else ("resume_or_run" if d.exists() else "run")
        counts[dec] = counts.get(dec, 0) + 1
        logger.info("[%s] %s -> %s", dec, name, st or "(chưa có)")
    logger.info("Tổng %d | skip=%d | run=%d | resume_or_run=%d", len(q), counts.get("skip", 0), counts.get("run", 0), counts.get("resume_or_run", 0))
    if a.dry_run:
        return
    idx_path = root / "runs" / f"runs_index_{a.queue}{'_debug' if a.debug else ''}.csv"
    index = {}
    if idx_path.exists():
        with open(idx_path, encoding="utf-8-sig", newline="") as f:
            index = {r["run_name"]: r for r in csv.DictReader(f)}
    n_fail = 0
    for i, s in enumerate(q, 1):
        name = run_name_of(s)
        t0 = time.time(); start = datetime.now(timezone.utc).isoformat()
        logger.info("(%d/%d) %s ...", i, len(q), name)
        r = subprocess.run(cmd_of(s, root, a.debug), cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace")
        d = runs_root / name
        status = (d / "STATUS").read_text(encoding="utf-8").strip() if (d / "STATUS").exists() else "failed"
        err = ""
        if r.returncode != 0:
            status = "failed"; n_fail += 1
            err = " | ".join((r.stderr or r.stdout or "").strip().splitlines()[-15:])[:2000]
            logger.error("[LỖI] %s (exit=%d): %s", name, r.returncode, err)
        else:
            logger.info("[OK] %s (%.1f phút)", name, (time.time() - t0) / 60)
        rec = {"run_name": name, "queue": a.queue, "arch": s["arch"], "model": s["model"], "loss": s["loss"], "seed": s["seed"],
               "extra": json.dumps({k: v for k, v in s.items() if k not in ("arch", "model", "loss", "seed")}),
               "status": status, "start_time": start, "end_time": datetime.now(timezone.utc).isoformat(),
               "duration_min": round((time.time() - t0) / 60, 2), "code_hash": code_hash, "error_message": err}
        md = d / "metrics_dev.json"; mt = d / "metrics_test.json"
        if md.exists():
            m = json.loads(md.read_text(encoding="utf-8"))
            rec["best_epoch"] = m.get("best_epoch", "")
            sc = [m[t]["f1_macro"] for t in ("sentiment", "topic") if t in m]
            rec["dev_macro_f1"] = round(sum(sc) / len(sc), 4) if sc else ""
        if mt.exists():
            m = json.loads(mt.read_text(encoding="utf-8"))
            rec["test_macro_f1_sent"] = round(m["sentiment"]["f1_macro"], 4) if "sentiment" in m else ""
            rec["test_macro_f1_topic"] = round(m["topic"]["f1_macro"], 4) if "topic" in m else ""
        index[name] = rec
        with open(idx_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
            for v in index.values():
                w.writerow({k: v.get(k, "") for k in FIELDS})
    logger.info("Xong hàng đợi %s: %d run, %d lỗi. Chỉ mục: %s", a.queue, len(q), n_fail, idx_path)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
