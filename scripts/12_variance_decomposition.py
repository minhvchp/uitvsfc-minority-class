"""R2.6 (REVISION_PLAN R1 i; docs/PROTOCOL_REVISION.md mục 9): bảng biến động thay Bảng 3 (PB26).

Mỗi setting PhoBERT-v2 (MT-sentiment, MT-topic, ST-sentiment, ST-topic), CẢ 6 phương pháp, mọi seed có
(mặc định 5 seed 42-46; --seeds để chọn). Metric: macro-F1 test (và F1 lớp thiểu số, tham khảo).
  - ANOVA một yếu tố theo phương pháp: F, p; σ²_method = max(0, (MS_b − MS_w)/S), σ²_seed = MS_w; tỉ lệ.
  - SD giữa các mean phương pháp (ddof=1) so với SE = σ_trong/√S, σ_trong = √MS_w.
  - between-method range, seed range TB/max, khoảng mọi run; ghi chú khi logit_adjust trùng CE (τ = 0).
Chỉ dùng phương pháp có đủ S seed (thiếu seed thì báo và bỏ phương pháp đó).

--hardware (Q5; scripts/hw_select.py): 3090 (mặc định) = s42-44 run __hw3090 + s45-46 run không hậu tố, toàn RTX 3090,
  tag thêm '_hw3090'; mixed = run không hậu tố như cũ.

Đầu ra: paper_assets/revision/T13_variance_<tag>.csv
Cách chạy:
    python scripts/12_variance_decomposition.py                                   # toàn 3090, mọi seed có
    python scripts/12_variance_decomposition.py --hardware mixed                  # bản lẫn máy (T13_variance_s42-46.csv)
    python scripts/12_variance_decomposition.py --hardware mixed --seeds 42 43 44 # đối chiếu Bảng 3 cũ (6 phương pháp)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import f_oneway

from src.config import project_root
from src.evaluation.aggregate import discover_runs

_sp = importlib.util.spec_from_file_location("hw_select", Path(__file__).resolve().parent / "hw_select.py")
HWS = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(HWS)

METHODS = ["ce", "weighted_ce", "focal", "cb", "oversample", "logit_adjust"]
SETTINGS = [("MT-sentiment", "multitask", "sentiment"), ("MT-topic", "multitask", "topic"),
            ("ST-sentiment", "sentiment", "sentiment"), ("ST-topic", "topic", "topic")]
MINORITY = {"sentiment": "Trung lập", "topic": "Khác"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--out_dir", default="paper_assets/revision")
    ap.add_argument("--hardware", choices=HWS.HARDWARE, default="3090")
    a = ap.parse_args()
    root = project_root()
    sel, _ = HWS.select_main(discover_runs(root / a.runs_dir, include_suffixed=True), a.hardware, set(a.seeds) if a.seeds else None)
    runs = [r for r in sel if r.model == "phobert-v2"]
    print(f"--hardware {a.hardware}: {len(runs)} run PhoBERT-v2; GPU: {sorted({HWS.gpu_short(r) for r in runs})}")
    seeds_all = sorted({r.seed for r in runs})
    tag = f"s{seeds_all[0]}-{seeds_all[-1]}" if seeds_all == list(range(seeds_all[0], seeds_all[-1] + 1)) else "s" + "_".join(map(str, seeds_all))
    tag += HWS.tag_suffix(a.hardware)
    rows = []
    for name, arch, task in SETTINGS:
        for metric in ("macro_f1", f"f1_{MINORITY[task]}"):
            vals, notes = {}, []
            for m in METHODS:
                g = sorted([r for r in runs if r.arch == arch and r.loss == m], key=lambda r: r.seed)
                v = []
                for r in g:
                    mt = r.metrics_test()[task]
                    v.append(100 * (mt["f1_macro"] if metric == "macro_f1" else mt["per_class_report"][MINORITY[task]]["f1-score"]))
                if len(v) != len(seeds_all):
                    notes.append(f"bỏ {m} (chỉ {len(v)}/{len(seeds_all)} seed)")
                    continue
                vals[m] = np.array(v)
                if m == "logit_adjust":
                    taus = [(r.config() or {}).get("tau", {}).get(task) for r in g]
                    if all(t == 0 for t in taus):
                        notes.append("logit_adjust τ=0 ở mọi seed → trùng CE")
            if len(vals) < 2:
                continue
            S = len(seeds_all); k = len(vals)
            means = np.array([v.mean() for v in vals.values()]); allv = np.concatenate(list(vals.values()))
            ms_b = S * ((means - allv.mean()) ** 2).sum() / (k - 1)
            ms_w = sum(((v - v.mean()) ** 2).sum() for v in vals.values()) / (k * (S - 1))
            F, p = f_oneway(*vals.values())
            var_m = max((ms_b - ms_w) / S, 0.0)
            ranges = np.array([v.max() - v.min() for v in vals.values()])
            rows.append({"setting": name, "metric": metric, "n_methods": k, "n_seeds": S, "seeds": ",".join(map(str, seeds_all)),
                         "methods": ",".join(vals), "between_method_range": means.max() - means.min(),
                         "best_method": list(vals)[int(means.argmax())], "worst_method": list(vals)[int(means.argmin())],
                         "sd_method_means_ddof1": means.std(ddof=1), "sigma_within": np.sqrt(ms_w), "se_within": np.sqrt(ms_w) / np.sqrt(S),
                         "ratio_sd_means_over_se": means.std(ddof=1) / (np.sqrt(ms_w) / np.sqrt(S)) if ms_w > 0 else np.nan,
                         "anova_F": F, "anova_p": p, "MS_between": ms_b, "MS_within": ms_w,
                         "var_method": var_m, "var_seed": ms_w, "ratio_var_method_over_seed": var_m / ms_w if ms_w > 0 else np.nan,
                         "seed_range_mean": ranges.mean(), "seed_range_max": ranges.max(), "all_runs_min": allv.min(), "all_runs_max": allv.max(),
                         "note": "; ".join(notes)})
    df = pd.DataFrame(rows)
    out = root / a.out_dir / f"T13_variance_{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(df[df.metric == "macro_f1"][["setting", "n_methods", "n_seeds", "between_method_range", "sd_method_means_ddof1", "se_within",
                                        "anova_F", "anova_p", "ratio_var_method_over_seed", "note"]].round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
