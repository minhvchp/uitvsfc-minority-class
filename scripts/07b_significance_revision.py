"""R2.5 (REVISION_PLAN; docs/PROTOCOL_REVISION.md mục 2-4): kiểm định cho bản sửa. KHÔNG sửa/ghi đè
07_significance.py hay T6/T6b cũ.

Họ so sánh (phương pháp vs CE, cùng model/setting/task, ghép theo seed):
  PhoBERT-v2: multitask × {weighted_ce, focal, cb, oversample, logit_adjust} × {sentiment, topic},
              sentiment × 5 phương pháp, topic × 5 phương pháp (20 dòng);
  XLM-R, ViSoBERT-spm: multitask × {cb, focal, logit_adjust} × 2 task (12 dòng).
  Dòng có dự đoán giống hệt CE ở MỌI seed (Δ ≡ 0) bị loại khỏi họ Holm (vẫn liệt kê).

Họ CHÍNH (macro-F1): approximate randomization 10.000 hoán vị mức (câu, seed) trên dữ liệu nối qua seed
  (RNG 54321) + Holm trên p KHÔNG làm tròn. Kèm paired bootstrap gộp seed 1.000 lần (RNG 12345, 1 bộ chỉ
  số câu chung mọi seed) cho CI và p tham khảo (Holm riêng).
Họ THỨ CẤP (F1 lớp thiểu số: Neutral/Other): như trên với RNG 54322 / 12346, Holm riêng.
Bootstrap PHÂN CẤP (mức seed, PB17): 10.000 lần (RNG 20261128); mỗi lần rút lại seed có hoàn lại ĐỘC LẬP
  cho phương pháp và CE, rút lại câu (chung), Δ = mean_method − mean_CE; CI 95% + p hai phía. Kèm Welch t-test
  trên giá trị theo seed. Áp cho cả 2 metric; không vào họ Holm chính.
Thứ tự duyệt dòng và RNG của phần randomization/bootstrap gộp seed giống 07_significance.py, nên với
  --seeds 42 43 44 cột macro-F1 tái lập được T6 cũ (script tự đối chiếu và in kết quả).

--hardware (Q5, Sai khác 2026-11-30 22:33 và 2026-12-01 07:33; scripts/hw_select.py): 3090 (mặc định) = s42-44 lấy run
  __hw3090, s45-46 run không hậu tố, toàn RTX 3090 -> tag thêm '_hw3090'; mixed = run không hậu tố như cũ (tag không đổi).

Đầu ra: paper_assets/revision/T_sig_macro_<tag>.csv, T_sig_minority_<tag>.csv (tag = s42-44 / s42-46 / s42-46_hw3090 ...)
Cách chạy:
    python scripts/07b_significance_revision.py --hardware mixed --seeds 42 43 44   # đối chiếu với T6 cũ
    python scripts/07b_significance_revision.py --hardware mixed                    # bản lẫn máy 5 seed (T_sig_*_s42-46.csv)
    python scripts/07b_significance_revision.py                                     # toàn 3090, 5 seed (T_sig_*_s42-46_hw3090.csv)
    python scripts/07b_significance_revision.py --n_perm 200 --n_boot 100 --n_hier 200 --runs_dir runs/_debug  # tự kiểm nhanh
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from src.config import project_root
from src.evaluation.aggregate import discover_runs, group_by

_sp = importlib.util.spec_from_file_location("hw_select", Path(__file__).resolve().parent / "hw_select.py")
HWS = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(HWS)

FAMILY = {
    ("multitask", "phobert-v2"): ["cb", "focal", "logit_adjust", "oversample", "weighted_ce"],
    ("sentiment", "phobert-v2"): ["cb", "focal", "logit_adjust", "oversample", "weighted_ce"],
    ("topic", "phobert-v2"): ["cb", "focal", "logit_adjust", "oversample", "weighted_ce"],
    ("multitask", "xlmr"): ["cb", "focal", "logit_adjust"],
    ("multitask", "visobert-spm"): ["cb", "focal", "logit_adjust"],
}
MINORITY = {"sentiment": 1, "topic": 3}
K = {"sentiment": 3, "topic": 4}


def f1_vec(yt, yp, k):
    cm = np.bincount(yt * k + yp, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float); s = cm.sum(0) + cm.sum(1)
    return np.where(s > 0, 2 * tp / np.where(s > 0, s, 1), 0.0)


def metric(yt, yp, k, kind, task):
    f = f1_vec(yt, yp, k)
    return float(f.mean()) if kind == "macro" else float(f[MINORITY[task]])


def holm(p):
    p = list(p); m = len(p); order = sorted(range(m), key=lambda i: p[i]); adj = [0.0] * m; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, p[i] * (m - r))); adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--n_hier", type=int, default=10000)
    ap.add_argument("--out_dir", default="paper_assets/revision")
    ap.add_argument("--hardware", choices=HWS.HARDWARE, default="3090")
    a = ap.parse_args()
    root = project_root()
    sel, dropped = HWS.select_main(discover_runs(root / a.runs_dir, include_suffixed=True), a.hardware, set(a.seeds) if a.seeds else None)
    runs = [r for r in sel if not r.model.startswith("tfidf-") and r.model != "visobert"]
    print(f"--hardware {a.hardware}: {len(runs)} run; GPU: {sorted({HWS.gpu_short(r) for r in runs})}; bỏ (không có bản 3090): {len(dropped)}")
    groups = group_by(runs, ("arch", "model"))
    cache = {}

    def pred(r):
        if r.run_name not in cache:
            cache[r.run_name] = pd.read_csv(r.run_dir / "predictions_test.csv", encoding="utf-8-sig")
        return cache[r.run_name]

    rows_spec = []
    for (arch, model), losses in sorted(FAMILY.items()):
        g = groups.get((arch, model), [])
        ce = {r.seed: r for r in g if r.loss == "ce"}
        for loss in losses:
            mm = {r.seed: r for r in g if r.loss == loss}
            seeds = sorted(set(ce) & set(mm))
            if not seeds:
                continue
            for task in (["sentiment", "topic"] if arch == "multitask" else [arch]):
                pairs = []
                for s in seeds:
                    x = pred(ce[s]).merge(pred(mm[s]), on="idx", suffixes=("_ce", "_m"))
                    pairs.append((s, x[f"true_{task}_ce"].to_numpy(), x[f"pred_{task}_ce"].to_numpy(), x[f"pred_{task}_m"].to_numpy()))
                rows_spec.append((arch, model, loss, task, pairs))
    if not rows_spec:
        sys.exit("Không có cặp (phương pháp, CE) nào.")
    seed_set = sorted({s for *_, p in rows_spec for s, *_ in p})
    tag = f"s{seed_set[0]}-{seed_set[-1]}" if seed_set == list(range(seed_set[0], seed_set[-1] + 1)) else "s" + "_".join(map(str, seed_set))
    tag += HWS.tag_suffix(a.hardware)

    out = {}
    for kind, rp, rb in (("macro", 54321, 12345), ("minority", 54322, 12346)):
        rng_perm, rng_boot = np.random.default_rng(rp), np.random.default_rng(rb)
        rng_hier = np.random.default_rng(20261128 if kind == "macro" else 20261129)
        recs = []
        for arch, model, loss, task, pairs in rows_spec:
            k = K[task]; n = len(pairs[0][1]); S = len(pairs)
            trivial = all(np.array_equal(c, m) for _, _, c, m in pairs)
            yt = np.concatenate([p[1] for p in pairs]); yc = np.concatenate([p[2] for p in pairs]); ym = np.concatenate([p[3] for p in pairs])
            obs = metric(yt, ym, k, kind, task) - metric(yt, yc, k, kind, task)
            # bootstrap gộp seed (như 07)
            d = np.empty(a.n_boot)
            for b in range(a.n_boot):
                ix = rng_boot.integers(0, n, n)
                d[b] = sum(metric(t[ix], m[ix], k, kind, task) - metric(t[ix], c[ix], k, kind, task) for _, t, c, m in pairs) / S
            lo, hi = np.percentile(d, [2.5, 97.5])
            p_boot = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            # randomization (như 07)
            cnt = 0
            for _ in range(a.n_perm):
                sw = rng_perm.random(len(yt)) < 0.5
                if abs(metric(yt, np.where(sw, ym, yc), k, kind, task) - metric(yt, np.where(sw, yc, ym), k, kind, task)) >= abs(obs) - 1e-12:
                    cnt += 1
            p_rand = (cnt + 1) / (a.n_perm + 1)
            # theo seed + Welch
            per_m = np.array([metric(t, m, k, kind, task) for _, t, c, m in pairs]); per_c = np.array([metric(t, c, k, kind, task) for _, t, c, m in pairs])
            welch = ttest_ind(per_m, per_c, equal_var=False) if S > 1 and (per_m.std() + per_c.std()) > 0 else None
            # bootstrap phân cấp
            h = np.empty(a.n_hier)
            for b in range(a.n_hier):
                ix = rng_hier.integers(0, n, n)
                sm = rng_hier.integers(0, S, S); sc = rng_hier.integers(0, S, S)
                fm = np.array([metric(t[ix], m[ix], k, kind, task) for _, t, c, m in pairs])
                fc = np.array([metric(t[ix], c[ix], k, kind, task) for _, t, c, m in pairs])
                h[b] = fm[sm].mean() - fc[sc].mean()
            hlo, hhi = np.percentile(h, [2.5, 97.5])
            recs.append({"metric": "macro_f1" if kind == "macro" else f"f1_{'Neutral' if task == 'sentiment' else 'Other'}",
                         "model": model, "setting": arch, "task": task, "method": loss, "n_seeds": S, "seeds": ",".join(str(s) for s, *_ in pairs),
                         "delta_obs_pp": 100 * obs, "delta_mean_of_seeds_pp": 100 * (per_m.mean() - per_c.mean()),
                         "ci95_lo_pp": 100 * lo, "ci95_hi_pp": 100 * hi, "p_boot": p_boot, "p_rand": p_rand,
                         "hier_ci95_lo_pp": 100 * hlo, "hier_ci95_hi_pp": 100 * hhi,
                         "p_hier": float(min(1.0, 2 * min((h <= 0).mean(), (h >= 0).mean()))),
                         "welch_t": float(welch.statistic) if welch else np.nan, "p_welch": float(welch.pvalue) if welch else np.nan,
                         "per_seed_method": ";".join(f"{100 * v:.2f}" for v in per_m), "per_seed_ce": ";".join(f"{100 * v:.2f}" for v in per_c),
                         "is_trivial_zero": trivial})
            print(f"[{kind}] {arch}/{model}/{loss}/{task}: Δ={100 * obs:+.2f} p_rand={p_rand:.4f} p_hier={recs[-1]['p_hier']:.4f} S={S}{' [Δ≡0]' if trivial else ''}")
        df = pd.DataFrame(recs)
        fam = ~df.is_trivial_zero
        for col in ("p_rand", "p_boot"):
            df[f"{col}_holm"] = np.nan
            df.loc[fam, f"{col}_holm"] = holm(df.loc[fam, col].tolist())
        df["in_holm_family"] = fam; df["m_family"] = int(fam.sum())
        out[kind] = df
        p = root / a.out_dir / f"T_sig_{kind}_{tag}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False, encoding="utf-8-sig")
        print(f"-> {p} (m = {int(fam.sum())}; còn ý nghĩa sau Holm randomization: {int((df.p_rand_holm < 0.05).sum())})")

    # đối chiếu T6 cũ khi đúng 3 seed 42-44
    t6p = next((p for p in (root / "paper_assets" / "tables" / "T6_significance.csv", root / "results" / "legacy_submitted" / "tables" / "T6_significance.csv") if p.exists()), None)
    if seed_set == [42, 43, 44] and a.n_perm == 10000 and a.n_boot == 1000 and a.hardware == "mixed" and t6p is not None:
        t6 = pd.read_csv(t6p, encoding="utf-8-sig").add_prefix("T6_")
        mg = out["macro"].merge(t6, left_on=["setting", "model", "method", "task"], right_on=["T6_arch", "T6_model", "T6_loss", "T6_task"])
        bad = sum(int(((mg[x] / (100 if x.endswith("_pp") else 1)).round(4) - mg[y]).abs().gt(1e-4).sum())
                  for x, y in (("delta_obs_pp", "T6_delta_observed"), ("p_rand", "T6_p_rand"), ("ci95_lo_pp", "T6_ci95_lo"),
                               ("ci95_hi_pp", "T6_ci95_hi"), ("p_boot", "T6_p_value_bootstrap")))
        print(f"Đối chiếu T6 cũ ({len(mg)} dòng × 5 cột Δ/p_rand/CI/p_boot): {bad} ô lệch > 1e-4"
              " (p Holm khác T6 là đúng thiết kế: bản sửa không làm tròn p trước khi hiệu chỉnh).")


if __name__ == "__main__":
    main()
