"""R4 bước 0: kiểm kê mọi run mới của hàng đợi Q1_A, Q1_B, Q2_A, Q2_B, Q3 (đọc trực tiếp thư mục run trên đĩa).

Danh sách kỳ vọng dựng lại bằng run_queue.build_queue (Q3 tính lại từ dev như lúc chạy).
Mỗi run: STATUS, code_hash (env.json), config_hash, best_epoch (history.jsonl), thời gian, GPU.
Đầu ra: paper_assets/revision/R4_run_inventory.csv. Exit 1 nếu có run thiếu / chưa finished / sai code_hash.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import yaml

from src.config import project_root

EXPECTED_CODE_HASH = "00228e6fd5"
QUEUES = ["Q1_A", "Q1_B", "Q2_A", "Q2_B", "Q3"]


def load_run_queue(root: Path):
    spec = importlib.util.spec_from_file_location("run_queue", root / "scripts" / "run_queue.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def best_epoch(run_dir: Path):
    h = run_dir / "history.jsonl"
    if not h.exists():
        return None
    rows = [json.loads(l) for l in h.read_text(encoding="utf-8").splitlines() if l.strip()]
    keys = [k for k in ("dev_macro_f1_sentiment", "dev_macro_f1_topic") if rows and k in rows[0]]
    if not keys:
        return None
    best = max(rows, key=lambda r: sum(r[k] for k in keys) / len(keys))  # hoà -> epoch sớm nhất
    return best.get("epoch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--out", default="paper_assets/revision/R4_run_inventory.csv")
    ap.add_argument("--queues", nargs="+", default=QUEUES, help="Mặc định Q1_A..Q3; Q4 dùng --queues Q4 --code_hash 1d71ffefb5")
    ap.add_argument("--code_hash", default=EXPECTED_CODE_HASH)
    a = ap.parse_args()
    root = project_root(); runs = root / a.runs_dir
    rq = load_run_queue(root)
    rows, seen = [], set()
    for q in a.queues:
        specs, _ = rq.build_queue(q, runs)
        idx_p = runs / f"runs_index_{q}.csv"
        idx = pd.read_csv(idx_p, encoding="utf-8-sig").drop_duplicates("run_name", keep="last").set_index("run_name") if idx_p.exists() else pd.DataFrame()
        for s in specs:
            name = rq.run_name_of(s)
            d = runs / name
            r = {"queue": q, "run_name": name, "exists": d.is_dir(), "dup_of_earlier_queue": name in seen}
            seen.add(name)
            st = (d / "STATUS").read_text(encoding="utf-8").strip() if (d / "STATUS").exists() else "MISSING"
            env = json.loads((d / "env.json").read_text(encoding="utf-8")) if (d / "env.json").exists() else {}
            cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) if (d / "config.yaml").exists() else {}
            r.update({"status": st, "code_hash": env.get("code_hash"), "config_hash": cfg.get("config_hash"),
                      "best_epoch_history": best_epoch(d),
                      "best_epoch_index": idx.loc[name, "best_epoch"] if name in idx.index else None,
                      "duration_min": round(env.get("duration_sec", float("nan")) / 60, 2) if env else None,
                      "start_time": env.get("start_time"), "end_time": env.get("end_time"), "gpu": env.get("gpu_name"),
                      "has_test_metrics": (d / "metrics_test.json").exists(), "has_pred_test": (d / "predictions_test.csv").exists()})
            r["ok"] = bool(r["exists"] and st == "finished" and r["code_hash"] == a.code_hash and r["has_test_metrics"] and r["has_pred_test"])
            rows.append(r)
    df = pd.DataFrame(rows)
    out = root / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df[["queue", "run_name", "status", "code_hash", "best_epoch_history", "best_epoch_index", "duration_min", "gpu", "ok"]].to_string(index=False))
    print("\nTheo hàng đợi:")
    print(df.groupby("queue").agg(n=("run_name", "size"), ok=("ok", "sum"), dup=("dup_of_earlier_queue", "sum"),
                                  minutes=("duration_min", "sum")).reindex(a.queues).to_string())
    bad = df[~df.ok]
    print(f"\nTổng {len(df)} dòng ({df.run_name.nunique()} run khác nhau) | lỗi: {len(bad)} -> {out}")
    if len(bad):
        print(bad.to_string(index=False)); sys.exit(1)


if __name__ == "__main__":
    main()
