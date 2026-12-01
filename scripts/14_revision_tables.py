"""R4 (REVISION_PLAN; docs/PROTOCOL_REVISION.md): bảng tổng hợp cho bản sửa. CHỈ đọc runs/, CHỈ ghi paper_assets/revision/.

Bảng:
  T11_main_5seed      mọi model × setting × phương pháp (run không hậu tố): acc, macro-F1, P/R/F1 từng lớp, mean ± SD (ddof=1),
                      n_seeds, seeds, hardware.
  T11b_main_3seed_old Bảng 2 cũ (40 ô, seed 42-44): mean, SD ddof=0 và ddof=1, cạnh giá trị 5 seed.
  T12_significance    gộp T_sig_macro_<tag>.csv + T_sig_minority_<tag>.csv (07b) + đối chiếu kết quả 3 seed.
  T13_variance        từ T13_variance_<tag>.csv (12) + so 'seed range TB' với 'between-method range' (6 pp; 5 pp tham khảo).
  T14_lr              dò lr (seed 42, dev + test) + kiểm tra độ vững CE/CB ở lr tốt nhất, 5 seed.
  T15_gamma_beta      lưới γ/β: dev + test 3 seed (42-44) cho mọi giá trị; 5 seed cho giá trị tốt nhất.
  T16_scarcity        mất cân bằng (undersample) vs khan hiếm (minority_fraction), ST CE, seed 42-44.
  T17_hw_reeval       R0.3 (inference) + R0.4 (__hw3090 vs run gốc seed 42).
  T18_dev_selection   dev (và test) mọi phương pháp Phase 1, 5 seed, xếp hạng.
  T19_dedup           test đầy đủ vs loại 46 câu trùng train vs loại thêm câu trùng dev; T19b: 7 cặp trùng dev-test.
  T20_relabel         đợt 1 (từ relabel1_analysis.csv); đợt 2 'chờ phiếu' nếu chưa có relabel2_analysis.csv.
Kiểm định bổ sung cho T14/T15 (kiểm tra độ vững, NGOÀI họ Holm): randomization 10.000 (RNG 54331/54332) +
  bootstrap phân cấp 10.000 (RNG 20261201/20261202), cùng thuật toán 07b.

--hardware (Q5; PROTOCOL_REVISION Sai khác 2026-11-30 22:33 và 2026-12-01 07:33; scripts/hw_select.py):
  3090 (mặc định): T11, T12, T13, T15, T19 dùng run toàn RTX 3090 (s42-44 = __hw3090, s45-46 = run không hậu tố),
    T12/T13 đọc T_sig_*_<tag>_hw3090.csv / T13_variance_<tag>_hw3090.csv (07b, 12 --hardware 3090); thêm T11c (3090 vs lẫn máy)
    và cột so với bản lẫn máy (*_mixed) ở T12, T13.
  mixed: hành vi cũ; T11, T12, T13, T15, T19 ghi thành *_mixed.
  T11b, T14, T16, T17, T18 luôn dùng run lẫn máy như cũ (Bảng 2 cũ, lr đã chốt, T16 thay bằng T16b, so phần cứng, lịch sử chọn).

Cách chạy:  python scripts/14_revision_tables.py                      (mọi bảng, toàn 3090)
            python scripts/14_revision_tables.py --only T20            (chỉ 1 bảng)
            python scripts/14_revision_tables.py --hardware mixed --only T11 T12 T13 T15 T19   (bản lẫn máy -> *_mixed)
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
from scipy.stats import ttest_ind

from src.config import project_root
from src.evaluation.aggregate import discover_runs

_sp = importlib.util.spec_from_file_location("hw_select", Path(__file__).resolve().parent / "hw_select.py")
HWS = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(HWS)
HW_TABLES = ["T11", "T12", "T13", "T15", "T19"]  # bảng chính: theo --hardware
OPT = {"audit_dir": "audit/idx_only", "relabel_source": "xlsx", "relabel_dir": "relabel"}  # đặt trong main (bản phát hành 2026-12-01)
OUT_SFX = ""  # "_mixed" khi ghi bảng chính ở chế độ --hardware mixed (đặt trong main)

SENT = ["Tiêu cực", "Trung lập", "Tích cực"]
TOPIC = ["Giảng viên", "Chương trình đào tạo - môn học", "Cơ sở vật chất", "Khác"]
LABELS = {"sentiment": SENT, "topic": TOPIC}
EN = {"Tiêu cực": "Negative", "Trung lập": "Neutral", "Tích cực": "Positive", "Giảng viên": "Lecturer",
      "Chương trình đào tạo - môn học": "Training_program", "Cơ sở vật chất": "Facility", "Khác": "Other"}
MINORITY = {"sentiment": "Trung lập", "topic": "Khác"}
MIN_IDX = {"sentiment": 1, "topic": 3}
METHODS = ["ce", "weighted_ce", "focal", "cb", "oversample", "logit_adjust"]
MODEL_ORDER = ["phobert-v2", "xlmr", "visobert-spm", "visobert", "tfidf-lr", "tfidf-nb", "tfidf-svm"]
ARCH_ORDER = ["multitask", "sentiment", "topic"]


def tasks_of(arch):
    return ["sentiment", "topic"] if arch == "multitask" else [arch]


def sd1(v):
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if len(v) > 1 else np.nan


def ms(v, d=2):
    v = np.asarray(v, float)
    return f"{v.mean():.{d}f} ± {sd1(v):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def write(df: pd.DataFrame, out_dir: Path, name: str, caption: str, md_cols=None, notes: list[str] | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name + OUT_SFX
    df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    md = (df[md_cols] if md_cols else df).copy()
    for c in md.columns:  # p-value: 4 chữ số
        if c.startswith("p_") and pd.api.types.is_float_dtype(md[c]):
            md[c] = md[c].map(lambda x: f"{x:.4f}" if x == x else "")
    body = md.to_markdown(index=False, floatfmt=".2f")
    txt = f"# {caption}\n\n" + body + "\n"
    if notes:
        txt += "\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    (out_dir / f"{name}.md").write_text(txt, encoding="utf-8")
    print(f"-> {out_dir / name}.csv ({len(df)} dòng)")


# ---------------------------------------------------------------- dữ liệu run
class Ctx:
    """suffix "" = run CHÍNH theo phần cứng (hw_select): mixed = run không hậu tố; 3090 = s42-44 __hw3090 + s45-46 không hậu tố.
    Hậu tố khác (lr.., g.., hw3090, ...) = đúng các run mang hậu tố đó."""

    def __init__(self, root: Path, runs_dir: str, hardware: str = "mixed"):
        self.root = root
        self.runs_root = root / runs_dir
        self.hw_mode = hardware
        self.all = discover_runs(self.runs_root, include_suffixed=True)
        self.main, self.dropped = HWS.select_main(self.all, hardware)
        self._pred = {}
        self._gpu = {}

    def _pool(self, suffix):
        return self.main if suffix == "" else [r for r in self.all if r.suffix == suffix]

    def find(self, arch, model, loss, seed, suffix=""):
        for r in self._pool(suffix):
            if (r.arch, r.model, r.loss, r.seed) == (arch, model, loss, seed):
                return r
        return None

    def group(self, arch, model, loss, suffix="", seeds=None):
        g = [r for r in self._pool(suffix) if (r.arch, r.model, r.loss) == (arch, model, loss)]
        if seeds is not None:
            g = [r for r in g if r.seed in seeds]
        return sorted(g, key=lambda r: r.seed)

    def gpu(self, r):
        if r.run_name in self._gpu:
            return self._gpu[r.run_name]
        env = r.env() or {}
        g = env.get("gpu_name")
        if g is None and r.loss == "logit_adjust":  # run ảo: lấy GPU của run CE nguồn
            src = self.find(r.arch, r.model, "ce", r.seed, r.suffix)
            g = (src.env() or {}).get("gpu_name") if src else None
        short = "3090" if g and "3090" in g else ("4060" if g and "4060" in g else ("CPU" if r.model.startswith("tfidf") else str(g)))
        self._gpu[r.run_name] = short
        return short

    def hardware(self, runs):
        by = {}
        for r in runs:
            by.setdefault(self.gpu(r), []).append(r.seed)
        return "; ".join(f"s{','.join(map(str, sorted(v)))}: {k}" for k, v in sorted(by.items(), key=lambda kv: min(kv[1])))

    def pred(self, r, split="test"):
        key = (r.run_name, split)
        if key not in self._pred:
            self._pred[key] = pd.read_csv(r.run_dir / f"predictions_{split}.csv", encoding="utf-8-sig")
        return self._pred[key]


def task_metrics(r, task, split="test"):
    m = (r.metrics_test() if split == "test" else r.metrics_dev())[task]
    out = {"acc": 100 * m["accuracy"], "macro_f1": 100 * m["f1_macro"]}
    for lab in LABELS[task]:
        rep = m["per_class_report"][lab]
        out[f"P_{EN[lab]}"] = 100 * rep["precision"]; out[f"R_{EN[lab]}"] = 100 * rep["recall"]; out[f"F1_{EN[lab]}"] = 100 * rep["f1-score"]
    return out


def dev_mean2(r):
    m = r.metrics_dev()
    return 100 * float(np.mean([m[t]["f1_macro"] for t in tasks_of(r.arch)]))


def summarize(ctx, runs, task, split="test", prefix=""):
    rows = [task_metrics(r, task, split) for r in runs]
    out = {"n_seeds": len(runs), "seeds": ",".join(str(r.seed) for r in runs), "hardware": ctx.hardware(runs)}
    for k in rows[0]:
        v = [x[k] for x in rows]
        out[f"{prefix}{k}_mean"] = float(np.mean(v)); out[f"{prefix}{k}_sd"] = sd1(v)
    return out


# ---------------------------------------------------------------- kiểm định (như 07b)
def f1_vec(yt, yp, k):
    cm = np.bincount(yt * k + yp, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float); s = cm.sum(0) + cm.sum(1)
    return np.where(s > 0, 2 * tp / np.where(s > 0, s, 1), 0.0)


def metric(yt, yp, k, kind, task):
    f = f1_vec(yt, yp, k)
    return float(f.mean()) if kind == "macro" else float(f[MIN_IDX[task]])


def compare_pairs(pairs, task, kind, rng_perm, rng_hier, n_perm=10000, n_hier=10000):
    """pairs: [(seed, y_true, pred_ref, pred_method)]. Δ = method − ref."""
    k = len(LABELS[task]); n = len(pairs[0][1]); S = len(pairs)
    yt = np.concatenate([p[1] for p in pairs]); yc = np.concatenate([p[2] for p in pairs]); ym = np.concatenate([p[3] for p in pairs])
    obs = metric(yt, ym, k, kind, task) - metric(yt, yc, k, kind, task)
    cnt = 0
    for _ in range(n_perm):
        sw = rng_perm.random(len(yt)) < 0.5
        cnt += abs(metric(yt, np.where(sw, ym, yc), k, kind, task) - metric(yt, np.where(sw, yc, ym), k, kind, task)) >= abs(obs) - 1e-12
    per_m = np.array([metric(t, m, k, kind, task) for _, t, c, m in pairs]); per_c = np.array([metric(t, c, k, kind, task) for _, t, c, m in pairs])
    h = np.empty(n_hier)
    for b in range(n_hier):
        ix = rng_hier.integers(0, n, n); sm = rng_hier.integers(0, S, S); sc = rng_hier.integers(0, S, S)
        fm = np.array([metric(t[ix], m[ix], k, kind, task) for _, t, c, m in pairs])
        fc = np.array([metric(t[ix], c[ix], k, kind, task) for _, t, c, m in pairs])
        h[b] = fm[sm].mean() - fc[sc].mean()
    w = ttest_ind(per_m, per_c, equal_var=False) if S > 1 and (per_m.std() + per_c.std()) > 0 else None
    lo, hi = np.percentile(h, [2.5, 97.5])
    return {"n_seeds": S, "delta_obs_pp": 100 * obs, "delta_mean_of_seeds_pp": 100 * (per_m.mean() - per_c.mean()),
            "p_rand": (cnt + 1) / (n_perm + 1), "hier_ci95_lo_pp": 100 * lo, "hier_ci95_hi_pp": 100 * hi,
            "p_hier": float(min(1.0, 2 * min((h <= 0).mean(), (h >= 0).mean()))),
            "p_welch": float(w.pvalue) if w else np.nan,
            "per_seed_method": ";".join(f"{100 * v:.2f}" for v in per_m), "per_seed_ref": ";".join(f"{100 * v:.2f}" for v in per_c)}


def make_pairs(ctx, ref_runs, m_runs, task):
    ref = {r.seed: r for r in ref_runs}; mm = {r.seed: r for r in m_runs}
    out = []
    for s in sorted(set(ref) & set(mm)):
        x = ctx.pred(ref[s]).merge(ctx.pred(mm[s]), on="idx", suffixes=("_c", "_m"))
        out.append((s, x[f"true_{task}_c"].to_numpy(), x[f"pred_{task}_c"].to_numpy(), x[f"pred_{task}_m"].to_numpy()))
    return out


# ---------------------------------------------------------------- T11 / T11b
def t11(ctx, out):
    rows = []
    keys = sorted({(r.arch, r.model, r.loss) for r in ctx.main},
                  key=lambda k: (MODEL_ORDER.index(k[1]) if k[1] in MODEL_ORDER else 99, ARCH_ORDER.index(k[0]), METHODS.index(k[2]) if k[2] in METHODS else 99))
    for arch, model, loss in keys:
        g = ctx.group(arch, model, loss)
        for task in tasks_of(arch):
            note = []
            if model == "visobert":
                note.append("ViSoBERT tokenizer lỗi (giữ để đối chiếu, xem T10)")
            if loss == "logit_adjust":
                taus = [((r.config() or {}).get("tau") or {}).get(task) for r in g]
                note.append("τ=" + "/".join(f"{t:g}" for t in taus))
            rows.append({"model": model, "setting": arch, "task": task, "method": loss, **summarize(ctx, g, task), "note": "; ".join(note)})
    df = pd.DataFrame(rows)
    view = df.copy()
    for c in ("acc", "macro_f1"):
        view[c] = [f"{a:.2f} ± {b:.2f}" if b == b else f"{a:.2f}" for a, b in zip(df[f"{c}_mean"], df[f"{c}_sd"])]
    view["minority_F1"] = [f"{r[f'F1_{EN[MINORITY[r.task]]}_mean']:.2f}" + (f" ± {r[f'F1_{EN[MINORITY[r.task]]}_sd']:.2f}" if r.n_seeds > 1 else "")
                           for _, r in df.iterrows()]
    view["minority_P"] = [f"{r[f'P_{EN[MINORITY[r.task]]}_mean']:.2f}" for _, r in df.iterrows()]
    view["minority_R"] = [f"{r[f'R_{EN[MINORITY[r.task]]}_mean']:.2f}" for _, r in df.iterrows()]
    df_md = view[["model", "setting", "task", "method", "n_seeds", "hardware", "acc", "macro_f1", "minority_F1", "minority_P", "minority_R", "note"]]
    df_md.to_csv(out / f"T11_main_5seed_view{OUT_SFX}.csv", index=False, encoding="utf-8-sig")
    if ctx.hw_mode == "3090":
        hwn = ["Mọi run trên RTX 3090 (PROTOCOL_REVISION, Sai khác 2026-11-30 22:33): seed 42-44 = run __hw3090 (Q4/Q5), seed 45-46 = run chính (Q1). TF-IDF: CPU.",
               "ViSoBERT (tokenizer lỗi) chỉ có run trên RTX 4060 nên không có ở bảng này (xem T11_main_5seed_mixed). So từng ô với bản lẫn máy: T11c_3090_vs_mixed."]
        cap = "T11. Kết quả chính trên test, 5 seed, toàn RTX 3090 (mean ± SD, ddof = 1; điểm %)"
        md_notes = "".join(f"- {n}\n" for n in hwn)
    else:
        hwn = ["Seed 42-44 chạy trên RTX 4060 Laptop, seed 45-46 trên RTX 3090 (cột hardware). Biến động do phần cứng: xem T17."]
        cap = "T11. Kết quả chính trên test, 5 seed (mean ± SD, ddof = 1; điểm %)"
        md_notes = "- Seed 42-44: RTX 4060 Laptop; seed 45-46: RTX 3090 (cột hardware). Biến động do phần cứng: T17.\n"
    write(df, out, "T11_main_5seed", cap,
          notes=["Đủ cột (P/R/F1 mọi lớp) trong T11_main_5seed.csv; bản rút gọn ở T11_main_5seed_view.csv.", *hwn,
                 "minority = Neutral (sentiment) / Other (topic). TF-IDF là mô hình tất định, 1 lần chạy."])
    (out / f"T11_main_5seed{OUT_SFX}.md").write_text(
        f"# {cap}\n\n" + df_md.to_markdown(index=False) + "\n\n" + md_notes +
        "- minority = Neutral (sentiment) / Other (topic). Mọi cột P/R/F1 từng lớp ở T11_main_5seed.csv.\n", encoding="utf-8")
    if ctx.hw_mode == "3090":
        t11c(df, out)
    return df


def t11c(df, out):
    """So từng ô T11 (toàn 3090) với bản lẫn máy T11_main_5seed_mixed.csv + thứ hạng phương pháp trong (model, setting, task)."""
    mx = pd.read_csv(out / "T11_main_5seed_mixed.csv", encoding="utf-8-sig")
    key = ["model", "setting", "task", "method"]
    rows = []
    for _, r in df.iterrows():
        q = mx[(mx.model == r.model) & (mx.setting == r.setting) & (mx.task == r.task) & (mx.method == r.method)]
        if not len(q):
            continue
        q = q.iloc[0]; mn = EN[MINORITY[r.task]]
        rec = {k: r[k] for k in key}
        rec.update({"n_seeds_3090": r.n_seeds, "hardware_mixed": q.hardware})
        for k, lab in (("macro_f1", "macro"), (f"F1_{mn}", "minF1"), ("acc", "acc")):
            rec[f"{lab}_3090"] = r[f"{k}_mean"]; rec[f"{lab}_sd_3090"] = r[f"{k}_sd"]
            rec[f"{lab}_mixed"] = q[f"{k}_mean"]; rec[f"{lab}_sd_mixed"] = q[f"{k}_sd"]
            rec[f"delta_{lab}"] = r[f"{k}_mean"] - q[f"{k}_mean"]
        rows.append(rec)
    d = pd.DataFrame(rows)
    nn = d.model.str.startswith("tfidf")
    for h in ("3090", "mixed"):
        for lab in ("macro", "minF1"):
            d[f"rank_{lab}_{h}"] = np.nan
            d.loc[~nn, f"rank_{lab}_{h}"] = d[~nn].groupby(["model", "setting", "task"])[f"{lab}_{h}"].rank(ascending=False, method="min")
    d["best_macro_changed"] = False
    for _, g in d[~nn].groupby(["model", "setting", "task"]):
        d.loc[g.index, "best_macro_changed"] = g.loc[g.macro_3090.idxmax(), "method"] != g.loc[g.macro_mixed.idxmax(), "method"]
    write(d, out, "T11c_3090_vs_mixed", "T11c. Kết quả chính: toàn RTX 3090 so với bản lẫn máy (s42-44 RTX 4060 + s45-46 RTX 3090), 5 seed",
          md_cols=["model", "setting", "task", "method", "macro_3090", "macro_mixed", "delta_macro", "minF1_3090", "minF1_mixed", "delta_minF1",
                   "rank_macro_3090", "rank_macro_mixed", "rank_minF1_3090", "rank_minF1_mixed"],
          notes=["delta = 3090 − lẫn máy (điểm %); hai bản chung run s45-46, chỉ khác s42-44 (run __hw3090 thay run RTX 4060).",
                 "rank: thứ hạng phương pháp (1 = cao nhất) trong cùng model/setting/task. TF-IDF chạy CPU, như nhau ở hai bản.",
                 "ViSoBERT (tokenizer lỗi) không có bản 3090 nên không có dòng."])
    return d


def t11b(ctx, out):
    ref = pd.read_csv(ctx.root / OPT["audit_dir"] / "table2_check.csv", encoding="utf-8-sig")
    mmap = {"Sent. macro-F1": ("sentiment", "macro_f1"), "Neutral F1": ("sentiment", "F1_Neutral"),
            "Topic macro-F1": ("topic", "macro_f1"), "Other F1": ("topic", "F1_Other")}
    rows = []
    for _, q in ref.iterrows():
        task, k = mmap[q.metric]
        g3 = ctx.group("multitask", q.model, q.method, seeds={42, 43, 44}); g5 = ctx.group("multitask", q.model, q.method)
        v3 = [task_metrics(r, task)[k] for r in g3]; v5 = [task_metrics(r, task)[k] for r in g5]
        rows.append({"model": q.model, "method": q.method, "metric": q.metric, "manuscript": q.manuscript,
                     "mean_3seed": np.mean(v3), "sd_ddof0_3seed": np.std(v3), "sd_ddof1_3seed": sd1(v3),
                     "n5": len(v5), "mean_5seed": np.mean(v5), "sd_ddof1_5seed": sd1(v5), "delta_mean_5_minus_3": np.mean(v5) - np.mean(v3),
                     "audit_mean": q["mean"], "match_audit": abs(np.mean(v3) - q["mean"]) < 1e-3})
    df = pd.DataFrame(rows)
    write(df, out, "T11b_main_3seed_old", "T11b. Bảng 2 cũ (đa nhiệm, seed 42-44) đối chiếu với 5 seed",
          notes=["Bản thảo dùng SD ddof = 0 (cột sd_ddof0_3seed); mọi bảng mới dùng ddof = 1.",
                 f"Tái lập Bảng 2 từ runs/: {int(df.match_audit.sum())}/{len(df)} ô mean khớp audit/table2_check.csv."])
    return df


# ---------------------------------------------------------------- T12 / T13
def t12(ctx, out, tag):
    parts = []
    hw = ctx.hw_mode == "3090"
    for kind in ("macro", "minority"):
        p5 = out / f"T_sig_{kind}_{tag}{HWS.tag_suffix(ctx.hw_mode)}.csv"; p3 = out / f"T_sig_{kind}_s42-44.csv"
        d5 = pd.read_csv(p5, encoding="utf-8-sig")
        d3 = pd.read_csv(p3, encoding="utf-8-sig")[["model", "setting", "task", "method", "delta_obs_pp", "p_rand", "p_rand_holm", "in_holm_family"]]
        d3 = d3.rename(columns={"delta_obs_pp": "delta_obs_pp_3seed", "p_rand": "p_rand_3seed", "p_rand_holm": "p_rand_holm_3seed", "in_holm_family": "in_family_3seed"})
        d = d5.merge(d3, on=["model", "setting", "task", "method"], how="left")
        d["family"] = "chính (macro-F1)" if kind == "macro" else "thứ cấp (F1 thiểu số)"
        d["sig_holm_rand"] = d.p_rand_holm < 0.05
        d["sig_holm_rand_3seed"] = d.p_rand_holm_3seed < 0.05
        d["sig_hier"] = d.p_hier < 0.05
        d["change_vs_3seed"] = np.select([d.sig_holm_rand & ~d.sig_holm_rand_3seed, ~d.sig_holm_rand & d.sig_holm_rand_3seed,
                                          d.sig_holm_rand & d.sig_holm_rand_3seed], ["MỚI có ý nghĩa", "MẤT ý nghĩa", "giữ ý nghĩa"], "")
        if hw:  # so với bản lẫn máy 5 seed (cùng thuật toán/RNG, chỉ khác run s42-44)
            dm = pd.read_csv(out / f"T_sig_{kind}_{tag}.csv", encoding="utf-8-sig")[["model", "setting", "task", "method", "delta_obs_pp", "p_rand", "p_rand_holm", "p_hier", "p_welch", "in_holm_family"]]
            dm = dm.rename(columns={c: f"{c}_mixed" for c in dm.columns if c not in ("model", "setting", "task", "method")})
            d = d.merge(dm, on=["model", "setting", "task", "method"], how="left")
            d["sig_holm_rand_mixed"] = d.p_rand_holm_mixed < 0.05
            d["sig_hier_mixed"] = d.p_hier_mixed < 0.05
            d["change_vs_mixed"] = np.select([d.sig_holm_rand & ~d.sig_holm_rand_mixed, ~d.sig_holm_rand & d.sig_holm_rand_mixed,
                                              d.sig_holm_rand & d.sig_holm_rand_mixed], ["MỚI có ý nghĩa", "MẤT ý nghĩa", "giữ ý nghĩa"], "")
            d["sign_changed_vs_mixed"] = np.sign(d.delta_obs_pp) != np.sign(d.delta_obs_pp_mixed)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    cols = ["family", "metric", "model", "setting", "task", "method", "n_seeds", "delta_obs_pp", "ci95_lo_pp", "ci95_hi_pp", "p_rand", "p_rand_holm",
            "p_boot", "p_boot_holm", "hier_ci95_lo_pp", "hier_ci95_hi_pp", "p_hier", "p_welch", "in_holm_family", "m_family",
            "sig_holm_rand", "sig_hier", "delta_obs_pp_3seed", "p_rand_3seed", "p_rand_holm_3seed", "sig_holm_rand_3seed", "change_vs_3seed",
            "per_seed_method", "per_seed_ce", "is_trivial_zero"]
    md = ["family", "model", "setting", "task", "method", "delta_obs_pp", "p_rand", "p_rand_holm", "hier_ci95_lo_pp", "hier_ci95_hi_pp", "p_hier", "p_welch", "change_vs_3seed"]
    if hw:
        cols += ["delta_obs_pp_mixed", "p_rand_mixed", "p_rand_holm_mixed", "p_hier_mixed", "p_welch_mixed", "in_holm_family_mixed",
                 "sig_holm_rand_mixed", "sig_hier_mixed", "change_vs_mixed", "sign_changed_vs_mixed"]
        md += ["delta_obs_pp_mixed", "p_rand_holm_mixed", "p_hier_mixed", "change_vs_mixed"]
    df = df[cols]
    m_macro = int(df[df.family.str.startswith("chính")].m_family.iloc[0]); m_min = int(df[~df.family.str.startswith("chính")].m_family.iloc[0])
    notes = [f"Họ chính macro-F1: m = {m_macro}; họ thứ cấp F1 thiểu số: m = {m_min} (Holm riêng).",
             "p_rand: approximate randomization 10.000 (RNG 54321 / 54322); p_boot: paired bootstrap gộp seed 1.000 (tham khảo);"
             " p_hier: bootstrap phân cấp 10.000 (seed + câu), không vào họ Holm; p_welch: Welch t-test trên giá trị theo seed.",
             "change_vs_3seed: so trạng thái 'còn ý nghĩa sau Holm randomization' với bản 3 seed (s42-44)."]
    if hw:
        notes = [f"Toàn RTX 3090: seed 42-44 = run __hw3090, seed 45-46 = run chính (07b --hardware 3090, T_sig_*_{tag}_hw3090.csv).", *notes[:2],
                 "change_vs_3seed: so với bản 3 seed cũ (s42-44, RTX 4060, như bản thảo).",
                 f"Cột *_mixed và change_vs_mixed: so với bản lẫn máy 5 seed (T_sig_*_{tag}.csv, T12_significance_mixed); sign_changed_vs_mixed: Δ đổi dấu."]
    write(df, out, "T12_significance", f"T12. Kiểm định phương pháp vs CE, {tag}{', toàn RTX 3090' if hw else ''} (Holm trên p không làm tròn)", md_cols=md, notes=notes)
    return df


def t13(ctx, out, tag):
    hw = ctx.hw_mode == "3090"
    d = pd.read_csv(out / f"T13_variance_{tag}{HWS.tag_suffix(ctx.hw_mode)}.csv", encoding="utf-8-sig")
    d["seed_range_gt_method_range"] = d.seed_range_mean > d.between_method_range
    # tham khảo: 5 phương pháp (bỏ logit_adjust) như Bảng 3 cũ
    ref = []
    for setting, arch, task in (("MT-sentiment", "multitask", "sentiment"), ("MT-topic", "multitask", "topic"),
                                ("ST-sentiment", "sentiment", "sentiment"), ("ST-topic", "topic", "topic")):
        means, ranges = [], []
        for m in METHODS[:5]:
            v = [task_metrics(r, task)["macro_f1"] for r in ctx.group(arch, "phobert-v2", m)]
            means.append(np.mean(v)); ranges.append(max(v) - min(v))
        ref.append({"setting": setting, "metric": "macro_f1", "between_method_range_5pp": max(means) - min(means), "seed_range_mean_5pp": np.mean(ranges)})
    d = d.merge(pd.DataFrame(ref), on=["setting", "metric"], how="left")
    d["seed_range_gt_method_range_5pp"] = np.where(d.between_method_range_5pp.notna(), d.seed_range_mean_5pp > d.between_method_range_5pp, np.nan)
    md = ["setting", "metric", "n_methods", "n_seeds", "between_method_range", "seed_range_mean", "seed_range_gt_method_range",
          "sd_method_means_ddof1", "se_within", "ratio_sd_means_over_se", "anova_F", "anova_p", "ratio_var_method_over_seed",
          "between_method_range_5pp", "seed_range_mean_5pp"]
    notes = ["σ²_method = max(0, (MS_b − MS_w)/S), σ²_seed = MS_w (ANOVA một yếu tố). SE = √MS_w/√S.",
             "Cột *_5pp: bỏ logit_adjust như Bảng 3 cũ, chỉ để đối chiếu (protocol mục 9 dùng 6 phương pháp)."]
    if hw:
        mcols = ["between_method_range", "seed_range_mean", "ratio_var_method_over_seed", "anova_F", "anova_p", "best_method", "worst_method"]
        dm = pd.read_csv(out / f"T13_variance_{tag}.csv", encoding="utf-8-sig")[["setting", "metric"] + mcols]
        d = d.merge(dm.rename(columns={c: f"{c}_mixed" for c in mcols}), on=["setting", "metric"], how="left")
        d["seed_range_gt_method_range_mixed"] = d.seed_range_mean_mixed > d.between_method_range_mixed
        md = md[:md.index("between_method_range_5pp")] + ["between_method_range_mixed", "seed_range_mean_mixed", "seed_range_gt_method_range_mixed",
                                                          "ratio_var_method_over_seed_mixed", "anova_p_mixed"]
        notes = [f"Toàn RTX 3090: seed 42-44 = run __hw3090, seed 45-46 = run chính (12 --hardware 3090, T13_variance_{tag}_hw3090.csv).", *notes,
                 f"Cột *_mixed: bản lẫn máy (T13_variance_{tag}.csv, T13_variance_mixed)."]
    write(d, out, "T13_variance", f"T13. Biến động: phương pháp vs seed, PhoBERT-v2, 6 phương pháp, {tag}{', toàn RTX 3090' if hw else ''}", md_cols=md, notes=notes)
    return d


# ---------------------------------------------------------------- T14 lr
def t14(ctx, out, n_perm, n_hier):
    rows = []
    for model in ("xlmr", "visobert-spm"):
        for lr, suf in ((1e-5, "lr1e-5"), (2e-5, ""), (3e-5, "lr3e-5"), (5e-5, "lr5e-5")):
            r = ctx.find("multitask", model, "ce", 42, suf)
            rd, rt = r.metrics_dev(), r.metrics_test()
            rows.append({"part": "A. dò lr (CE, seed 42)", "model": model, "lr": lr, "run": r.run_name, "hardware": ctx.gpu(r),
                         "dev_sent_macro": 100 * rd["sentiment"]["f1_macro"], "dev_topic_macro": 100 * rd["topic"]["f1_macro"], "dev_mean2": dev_mean2(r),
                         "test_sent_macro": 100 * rt["sentiment"]["f1_macro"], "test_topic_macro": 100 * rt["topic"]["f1_macro"],
                         "test_F1_Neutral": 100 * rt["sentiment"]["per_class_report"]["Trung lập"]["f1-score"],
                         "test_F1_Other": 100 * rt["topic"]["per_class_report"]["Khác"]["f1-score"]})
        hw = ctx.find("multitask", model, "ce", 42, "hw3090")
        if hw:
            rd, rt = hw.metrics_dev(), hw.metrics_test()
            rows.append({"part": "A. dò lr (CE, seed 42)", "model": model, "lr": 2e-5, "run": hw.run_name + " (tham khảo, không dùng để chọn)", "hardware": "3090",
                         "dev_sent_macro": 100 * rd["sentiment"]["f1_macro"], "dev_topic_macro": 100 * rd["topic"]["f1_macro"], "dev_mean2": dev_mean2(hw),
                         "test_sent_macro": 100 * rt["sentiment"]["f1_macro"], "test_topic_macro": 100 * rt["topic"]["f1_macro"],
                         "test_F1_Neutral": 100 * rt["sentiment"]["per_class_report"]["Trung lập"]["f1-score"],
                         "test_F1_Other": 100 * rt["topic"]["per_class_report"]["Khác"]["f1-score"]})
    a = pd.DataFrame(rows)
    sel = a[~a.run.str.contains("tham khảo")]
    best = {m: sorted(((g.dev_mean2.round(8).iloc[i], -g.lr.iloc[i]) for i in range(len(g))), reverse=True)[0] for m, g in sel.groupby("model")}
    a["chosen"] = [(not str(r.run).endswith("(tham khảo, không dùng để chọn)")) and abs(r.lr + best[r.model][1]) < 1e-12 for _, r in a.iterrows()]
    # B. độ vững: CE, CB ở lr tốt nhất, 5 seed, so với lr 2e-5
    rows, tests = [], []
    rp = {"macro": np.random.default_rng(54331), "minority": np.random.default_rng(54332)}
    rh = {"macro": np.random.default_rng(20261201), "minority": np.random.default_rng(20261202)}
    for model in ("xlmr", "visobert-spm"):
        blr = -best[model][1]
        if abs(blr - 2e-5) < 1e-12:
            continue
        suf = f"lr{blr:.0e}".replace("e-0", "e-")
        for lr, s in ((2e-5, ""), (blr, suf)):
            for loss in ("ce", "cb"):
                g = ctx.group("multitask", model, loss, s)
                for task in ("sentiment", "topic"):
                    sm = summarize(ctx, g, task)
                    rows.append({"part": "B. độ vững 5 seed", "model": model, "lr": lr, "method": loss, "task": task, "n_seeds": sm["n_seeds"], "hardware": sm["hardware"],
                                 "macro_f1": ms([task_metrics(r, task)["macro_f1"] for r in g]),
                                 "minority_F1": ms([task_metrics(r, task)[f"F1_{EN[MINORITY[task]]}"] for r in g]),
                                 "macro_mean": sm["macro_f1_mean"], "macro_sd": sm["macro_f1_sd"],
                                 "dev_mean2": ms([dev_mean2(r) for r in g])})
            for task in ("sentiment", "topic"):
                pairs = make_pairs(ctx, ctx.group("multitask", model, "ce", s), ctx.group("multitask", model, "cb", s), task)
                for kind in ("macro", "minority"):
                    res = compare_pairs(pairs, task, kind, rp[kind], rh[kind], n_perm, n_hier)
                    tests.append({"part": "C. CB vs CE (ngoài họ Holm)", "model": model, "lr": lr, "task": task,
                                  "metric": "macro_f1" if kind == "macro" else f"F1_{EN[MINORITY[task]]}", **res})
                    print(f"[T14] {model} lr={lr:g} {task} {kind}: Δ={res['delta_obs_pp']:+.2f} p_rand={res['p_rand']:.4f} p_hier={res['p_hier']:.4f}")
    b = pd.DataFrame(rows); c = pd.DataFrame(tests)
    df = pd.concat([a, b, c], ignore_index=True)
    write(df, out, "T14_lr", "T14. Dò learning rate (XLM-R, ViSoBERT-spm, đa nhiệm) và kiểm tra độ vững ở lr tốt nhất",
          md_cols=None, notes=["A: chọn theo dev macro-F1 TB 2 task (hoà → lr nhỏ hơn). Run lr 2e-5 seed 42 là run cũ (RTX 4060); các lr khác chạy trên RTX 3090."
                               " Dòng __hw3090 (2e-5 trên 3090) chỉ để tham khảo, không dùng để chọn (protocol mục 5).",
                               "B: CE và CB ở lr tốt nhất, seed 42-46 (3090) cạnh lr 2e-5 (s42-44 4060, s45-46 3090). Kiểm tra độ vững, không thay bảng chính.",
                               "C: CB vs CE trong cùng lr, randomization 10.000 (RNG 54331/54332) + bootstrap phân cấp 10.000 (RNG 20261201/20261202); p KHÔNG hiệu chỉnh, ngoài họ Holm."])
    _md_parts(out, "T14_lr", [("A. Dò lr (CE, seed 42)", a, ["model", "lr", "hardware", "dev_sent_macro", "dev_topic_macro", "dev_mean2", "test_sent_macro", "test_topic_macro", "test_F1_Neutral", "test_F1_Other", "chosen", "run"]),
                              ("B. Độ vững 5 seed", b, ["model", "lr", "method", "task", "n_seeds", "hardware", "macro_f1", "minority_F1", "dev_mean2"]),
                              ("C. CB vs CE trong cùng lr (ngoài họ Holm)", c, ["model", "lr", "task", "metric", "n_seeds", "delta_obs_pp", "p_rand", "hier_ci95_lo_pp", "hier_ci95_hi_pp", "p_hier", "p_welch"])],
             "T14. Dò learning rate và kiểm tra độ vững")
    return df


def _md_parts(out, name, parts, caption):
    txt = f"# {caption}\n\n"
    for title, d, cols in parts:
        if len(d):
            v = d[[c for c in cols if c in d.columns]].copy()
            for c in v.columns:  # định dạng sẵn thành chuỗi (tabulate tự đổi "0.99999" về số rồi làm tròn .4g -> "1")
                if pd.api.types.is_float_dtype(v[c]):
                    fmt = "{:g}" if c in ("value", "lr") else ("{:.4f}" if c.startswith("p_") else "{:.2f}")
                    v[c] = v[c].map(lambda x, f=fmt: f.format(x) if x == x else "")
            txt += f"## {title}\n\n" + v.to_markdown(index=False, disable_numparse=True) + "\n\n"
    name = name + OUT_SFX
    old = (out / f"{name}.md").read_text(encoding="utf-8")
    notes = old[old.find("\n- "):] if "\n- " in old else ""
    (out / f"{name}.md").write_text(txt + notes.strip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------- T15 γ/β
def t15(ctx, out, n_perm, n_hier):
    rows = []
    grid = [("focal", "γ", v, "" if v == 2.0 else f"g{v:g}") for v in (0.5, 1.0, 2.0, 3.0)] + \
           [("cb", "β", v, "" if v == 0.9999 else f"b{v:g}") for v in (0.999, 0.9999, 0.99999)]
    for loss, pname, v, suf in grid:
        g = ctx.group("multitask", "phobert-v2", loss, suf, seeds={42, 43, 44})
        rec = {"part": "A. lưới (seed 42-44)", "method": loss, "param": pname, "value": v, "default": suf == "", "n_seeds": len(g), "hardware": ctx.hardware(g),
               "dev_mean2": np.mean([dev_mean2(r) for r in g]), "dev_mean2_sd": sd1([dev_mean2(r) for r in g])}
        for split in ("dev", "test"):
            for task in ("sentiment", "topic"):
                vals = [task_metrics(r, task, split) for r in g]
                rec[f"{split}_{task}_macro"] = ms([x["macro_f1"] for x in vals])
                rec[f"{split}_{task}_minF1"] = ms([x[f"F1_{EN[MINORITY[task]]}"] for x in vals])
        rows.append(rec)
    a = pd.DataFrame(rows)
    a["chosen"] = False
    for loss, g in a.groupby("method"):
        best = sorted(((round(r.dev_mean2, 8), r.default, i) for i, r in g.iterrows()), reverse=True)[0]
        a.loc[best[2], "chosen"] = True
    # B. 5 seed cho giá trị tốt nhất (nếu ≠ mặc định) cạnh mặc định và CE
    rows, tests = [], []
    rp = {"macro": np.random.default_rng(54333), "minority": np.random.default_rng(54334)}
    rh = {"macro": np.random.default_rng(20261203), "minority": np.random.default_rng(20261204)}
    ce5 = ctx.group("multitask", "phobert-v2", "ce")
    for _, best in a[a.chosen & ~a.default].iterrows():
        suf = f"{'g' if best.method == 'focal' else 'b'}{best.value:g}"
        for lab, s in (("tốt nhất " + f"{best.param}={best.value:g}", suf), ("mặc định", "")):
            g = ctx.group("multitask", "phobert-v2", best.method, s)
            for task in ("sentiment", "topic"):
                rows.append({"part": "B. test 5 seed", "method": best.method, "param": best.param, "value": best.value if s else (2.0 if best.method == "focal" else 0.9999),
                             "which": lab, "task": task, "n_seeds": len(g), "hardware": ctx.hardware(g),
                             "macro_f1": ms([task_metrics(r, task)["macro_f1"] for r in g]),
                             "minority_F1": ms([task_metrics(r, task)[f"F1_{EN[MINORITY[task]]}"] for r in g]),
                             "dev_mean2": ms([dev_mean2(r) for r in g])})
                for kind in ("macro", "minority"):
                    res = compare_pairs(make_pairs(ctx, ce5, g, task), task, kind, rp[kind], rh[kind], n_perm, n_hier)
                    tests.append({"part": "C. vs CE 5 seed (ngoài họ Holm)", "method": best.method, "param": best.param, "which": lab, "task": task,
                                  "metric": "macro_f1" if kind == "macro" else f"F1_{EN[MINORITY[task]]}", **res})
                    print(f"[T15] {best.method} {lab} {task} {kind}: Δ={res['delta_obs_pp']:+.2f} p_rand={res['p_rand']:.4f} p_hier={res['p_hier']:.4f}")
    b = pd.DataFrame(rows); c = pd.DataFrame(tests)
    df = pd.concat([a, b, c], ignore_index=True)
    hwnote = ("Toàn RTX 3090: giá trị mặc định (γ = 2, β = 0.9999) và CE lấy s42-44 = run __hw3090, s45-46 = run chính; các giá trị khác của lưới = run Q3 (RTX 3090)."
              " Bản lẫn máy: T15_gamma_beta_mixed. T15b (script 18) là cùng phép so sánh với RNG khác (54335/54336)." if ctx.hw_mode == "3090" else
              "Giá trị mặc định (γ = 2, β = 0.9999) seed 42-44 chạy trên RTX 4060; các giá trị khác của lưới chạy trên RTX 3090 (xem T17 cho cỡ sai khác phần cứng).")
    write(df, out, "T15_gamma_beta", "T15. Lưới γ (focal) và β (CB), PhoBERT-v2 đa nhiệm" + (", toàn RTX 3090" if ctx.hw_mode == "3090" else ""),
          notes=["A: dev và test (mean ± SD, ddof = 1) của MỌI giá trị lưới, seed 42-44. Chọn theo dev macro-F1 TB 2 task, TB 3 seed (hoà → mặc định).",
                 hwnote,
                 "B/C: giá trị tốt nhất ≠ mặc định → thêm seed 45, 46; so với CE 5 seed, randomization 10.000 (RNG 54333/54334) + bootstrap phân cấp (RNG 20261203/20261204), p không hiệu chỉnh, ngoài họ Holm."])
    _md_parts(out, "T15_gamma_beta", [("A. Lưới (seed 42-44)", a, ["method", "param", "value", "default", "hardware", "dev_mean2", "dev_sentiment_macro", "dev_topic_macro",
                                                                   "test_sentiment_macro", "test_topic_macro", "test_sentiment_minF1", "test_topic_minF1", "chosen"]),
                                      ("B. Test 5 seed", b, ["method", "which", "task", "n_seeds", "hardware", "macro_f1", "minority_F1", "dev_mean2"]),
                                      ("C. So với CE 5 seed (ngoài họ Holm)", c, ["method", "which", "task", "metric", "delta_obs_pp", "p_rand", "hier_ci95_lo_pp", "hier_ci95_hi_pp", "p_hier", "p_welch"])],
             "T15. Lưới γ (focal) và β (CB), PhoBERT-v2 đa nhiệm" + (", toàn RTX 3090" if ctx.hw_mode == "3090" else ""))
    return df


# ---------------------------------------------------------------- T16 khan hiếm
def t16(ctx, out):
    tr = pd.read_parquet(ctx.root / "data" / "interim" / "train.parquet")
    rows = []
    for task in ("sentiment", "topic"):
        col = f"{task}_label"
        full_counts = {LABELS[task][i]: int(c) for i, c in tr[col].value_counts().sort_index().items()}
        conds = [("đầy đủ (s42-44)", "", {42, 43, 44}), ("đầy đủ (5 seed, tham khảo)", "", None),
                 ("tỉ lệ 3:1", "us3to1", None), ("tỉ lệ 1:1", "us1to1", None), ("số lượng 50%", "minfrac0.5", None), ("số lượng 25%", "minfrac0.25", None)]
        base = None
        for lab, suf, seeds in conds:
            g = ctx.group(task, "phobert-v2", "ce", suf, seeds=seeds)
            cfg = (g[0].config() or {}).get("train_subset")
            counts = cfg["counts"] if cfg else full_counts
            n_min = counts[MINORITY[task]]
            mx = max(counts.values())
            vals = [task_metrics(r, task) for r in g]
            mn = EN[MINORITY[task]]
            rec = {"task": task, "condition": lab, "axis": "tỉ lệ" if suf.startswith("us") else ("số lượng" if suf.startswith("minfrac") else "gốc"),
                   "n_train": sum(counts.values()), "n_minority_train": n_min, "max_class_over_minority": mx / n_min,
                   "train_counts": "; ".join(f"{EN[k]}={v}" for k, v in counts.items()), "n_seeds": len(g), "hardware": ctx.hardware(g)}
            for k in ("macro_f1", f"F1_{mn}", f"P_{mn}", f"R_{mn}", "acc"):
                v = [x[k] for x in vals]
                rec[f"{k.replace(mn, 'min')}_mean"] = np.mean(v); rec[f"{k.replace(mn, 'min')}_sd"] = sd1(v)
            if lab.startswith("đầy đủ (s42"):
                base = rec
            rec["delta_minF1_vs_full"] = rec["F1_min_mean"] - base["F1_min_mean"]
            rec["delta_macro_vs_full"] = rec["macro_f1_mean"] - base["macro_f1_mean"]
            rows.append(rec)
    df = pd.DataFrame(rows)
    view = df[["task", "condition", "n_train", "n_minority_train", "max_class_over_minority", "n_seeds", "hardware"]].copy()
    for k in ("F1_min", "P_min", "R_min", "macro_f1"):
        view[k] = [f"{m:.2f} ± {s:.2f}" for m, s in zip(df[f"{k}_mean"], df[f"{k}_sd"])]
    view["Δ F1_min vs đầy đủ"] = df.delta_minF1_vs_full.round(2); view["Δ macro vs đầy đủ"] = df.delta_macro_vs_full.round(2)
    write(df, out, "T16_scarcity", "T16. Mất cân bằng (tỉ lệ) vs khan hiếm tuyệt đối (số lượng), PhoBERT-v2 đơn nhiệm, CE")
    (out / "T16_scarcity.md").write_text("# T16. Mất cân bằng (tỉ lệ) vs khan hiếm tuyệt đối (số lượng), PhoBERT-v2 đơn nhiệm, CE\n\n" + view.to_markdown(index=False, floatfmt=".2f") +
                                         "\n\n- Thí nghiệm mô tả (không vào họ Holm). min = Neutral (sentiment) / Other (topic). mean ± SD ddof = 1, seed 42-44.\n"
                                         "- Tập con train rút một lần (data_seed 2026), lồng nhau; dev/test giữ nguyên.\n"
                                         "- Dòng 'đầy đủ (s42-44)' là run cũ trên RTX 4060; mọi tập con chạy trên RTX 3090 (xem T17). Δ so với 'đầy đủ (s42-44)'.\n", encoding="utf-8")
    return df


# ---------------------------------------------------------------- T17 phần cứng
def t17(ctx, out):
    rows = []
    r0 = pd.read_csv(ctx.root / "paper_assets" / "revision" / "R0_reeval.csv", encoding="utf-8-sig")
    for _, q in r0.iterrows():
        rows.append({"part": "A. R0.3 inference lại checkpoint cũ trên 3090", **{k: q[k] for k in r0.columns}})
    for model in ("phobert-v2", "xlmr"):
        o = ctx.find("multitask", model, "ce", 42); h = ctx.find("multitask", model, "ce", 42, "hw3090")
        g5 = ctx.group("multitask", model, "ce")
        po, ph = ctx.pred(o), ctx.pred(h)
        for task in ("sentiment", "topic"):
            mo, mh = task_metrics(o, task), task_metrics(h, task)
            mn = EN[MINORITY[task]]
            diff = float((po[f"pred_{task}"].to_numpy() != ph[f"pred_{task}"].to_numpy()).mean() * 100)
            seed_sd = sd1([task_metrics(r, task)["macro_f1"] for r in g5]); seed_sd_min = sd1([task_metrics(r, task)[f"F1_{mn}"] for r in g5])
            rows.append({"part": "B. R0.4 huấn luyện lại seed 42 trên 3090", "model": model, "task": task,
                         "run_4060": o.run_name, "run_3090": h.run_name,
                         "best_epoch_4060": _best_epoch(o), "best_epoch_3090": _best_epoch(h),
                         "dev_mean2_4060": dev_mean2(o), "dev_mean2_3090": dev_mean2(h),
                         "macro_f1_4060": mo["macro_f1"], "macro_f1_3090": mh["macro_f1"], "delta_macro_pp": mh["macro_f1"] - mo["macro_f1"],
                         "minF1_4060": mo[f"F1_{mn}"], "minF1_3090": mh[f"F1_{mn}"], "delta_minF1_pp": mh[f"F1_{mn}"] - mo[f"F1_{mn}"],
                         "acc_4060": mo["acc"], "acc_3090": mh["acc"], "pct_test_pred_differ": diff,
                         "seed_sd_macro_5seed": seed_sd, "abs_delta_over_seed_sd": abs(mh["macro_f1"] - mo["macro_f1"]) / seed_sd,
                         "seed_sd_minF1_5seed": seed_sd_min,
                         "duration_min_4060": round((o.env() or {}).get("duration_sec", np.nan) / 60, 1), "duration_min_3090": round((h.env() or {}).get("duration_sec", np.nan) / 60, 1)})
    df = pd.DataFrame(rows)
    write(df, out, "T17_hw_reeval", "T17. Kiểm tra tái lập (R0.3) và phần cứng (R0.4, __hw3090 vs run gốc seed 42)")
    b = df[df.part.str.startswith("B")]
    a = df[df.part.str.startswith("A")].dropna(axis=1, how="all")
    txt = ("# T17. Kiểm tra tái lập và phần cứng\n\n## A. R0.3: nạp checkpoint cũ (4060), dự đoán lại trên 3090\n\n" + a.drop(columns=["part"]).to_markdown(index=False, floatfmt=".4g") +
           "\n\n## B. R0.4: huấn luyện lại seed 42 trên RTX 3090 (cùng config_hash) so với run gốc trên RTX 4060\n\n" +
           b[["model", "task", "best_epoch_4060", "best_epoch_3090", "dev_mean2_4060", "dev_mean2_3090", "macro_f1_4060", "macro_f1_3090", "delta_macro_pp",
              "minF1_4060", "minF1_3090", "delta_minF1_pp", "pct_test_pred_differ", "seed_sd_macro_5seed", "abs_delta_over_seed_sd"]].to_markdown(index=False, floatfmt=".2f") +
           "\n\n- Cùng seed, cùng config_hash, khác GPU/driver/phiên bản thư viện/code_hash (7144ac7f2f hoặc fb33b008bb → 00228e6fd5): đây là 'implementation variance'."
           " seed_sd_macro_5seed: SD (ddof = 1) giữa 5 seed của cấu hình đó, để so cỡ.\n- Run __hw3090 không thay run cũ và không vào bảng chính.\n")
    (out / "T17_hw_reeval.md").write_text(txt, encoding="utf-8")
    return df


def _best_epoch(r):
    h = r.history()
    keys = [k for k in ("dev_macro_f1_sentiment", "dev_macro_f1_topic") if h and k in h[0]]
    return max(h, key=lambda x: sum(x[k] for k in keys) / len(keys))["epoch"] if keys else None


# ---------------------------------------------------------------- T18 dev
def t18(ctx, out):
    rows = []
    for arch in ARCH_ORDER:
        for task in tasks_of(arch) + (["mean2"] if arch == "multitask" else []):
            for m in METHODS:
                g = ctx.group(arch, "phobert-v2", m)
                if task == "mean2":
                    dv = [dev_mean2(r) for r in g]; tv = [np.mean([task_metrics(r, t)["macro_f1"] for t in tasks_of(arch)]) for r in g]
                    dmin = tmin = [np.nan]
                else:
                    dv = [task_metrics(r, task, "dev")["macro_f1"] for r in g]; tv = [task_metrics(r, task)["macro_f1"] for r in g]
                    dmin = [task_metrics(r, task, "dev")[f"F1_{EN[MINORITY[task]]}"] for r in g]; tmin = [task_metrics(r, task)[f"F1_{EN[MINORITY[task]]}"] for r in g]
                rows.append({"setting": arch, "task": task, "method": m, "n_seeds": len(g), "dev_macro_mean": np.mean(dv), "dev_macro_sd": sd1(dv),
                             "test_macro_mean": np.mean(tv), "test_macro_sd": sd1(tv), "dev_minF1_mean": np.mean(dmin), "test_minF1_mean": np.mean(tmin)})
    df = pd.DataFrame(rows)
    df["dev_rank"] = df.groupby(["setting", "task"]).dev_macro_mean.rank(ascending=False, method="min").astype(int)
    df["test_rank"] = df.groupby(["setting", "task"]).test_macro_mean.rank(ascending=False, method="min").astype(int)
    df["dev_best"] = df.dev_rank == 1
    view = df[["setting", "task", "method", "n_seeds"]].copy()
    view["dev macro-F1"] = [f"{a:.2f} ± {b:.2f}" for a, b in zip(df.dev_macro_mean, df.dev_macro_sd)]
    view["test macro-F1"] = [f"{a:.2f} ± {b:.2f}" for a, b in zip(df.test_macro_mean, df.test_macro_sd)]
    view["dev_rank"] = df.dev_rank; view["test_rank"] = df.test_rank
    view["dev min F1"] = df.dev_minF1_mean.round(2); view["test min F1"] = df.test_minF1_mean.round(2)
    write(df, out, "T18_dev_selection", "T18. Dev (và test) của mọi phương pháp Phase 1, PhoBERT-v2, 5 seed")
    sp = df[df.dev_best]
    agree = [f"{r.setting}/{r.task}: dev chọn {r.method} → hạng test {r.test_rank}" for _, r in sp.iterrows()]
    (out / "T18_dev_selection.md").write_text("# T18. Dev (và test) của mọi phương pháp Phase 1, PhoBERT-v2, 5 seed (mean ± SD, ddof = 1)\n\n" + view.to_markdown(index=False) +
                                              "\n\n- task = mean2: trung bình macro-F1 2 task (tiêu chí chọn trên dev của đa nhiệm).\n"
                                              "- logit_adjust chọn τ bằng chính macro-F1 dev (τ = 0 nằm trong lưới) nên dev của nó ≥ dev của CE theo cấu trúc; hạng dev của logit_adjust là lạc quan.\n- " + "\n- ".join(agree) + "\n", encoding="utf-8")
    return df


# ---------------------------------------------------------------- T19 dedup
def _f1s(yt, yp, k):
    cm = np.bincount(yt * k + yp, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float); s = cm.sum(0) + cm.sum(1)
    f = np.where(s > 0, 2 * tp / np.where(s > 0, s, 1), 0.0)
    return f, tp.sum() / len(yt)


def t19(ctx, out):
    ov = json.loads((ctx.root / "data" / "interim" / "test_overlap_ids.json").read_text(encoding="utf-8"))
    x46 = set(ov["strong_normalized"])
    dt = pd.read_csv(ctx.root / OPT["audit_dir"] / "dup_dev_test_detail.csv", encoding="utf-8-sig")  # chỉ idx + nhãn (scripts/audit/a02_data.py)
    x7 = set(dt.idx_test.astype(int))
    xall = x46 | x7
    rows = []
    keys = sorted({(r.arch, r.model, r.loss) for r in ctx.main if r.model != "visobert"},
                  key=lambda k: (MODEL_ORDER.index(k[1]) if k[1] in MODEL_ORDER else 99, ARCH_ORDER.index(k[0]), METHODS.index(k[2]) if k[2] in METHODS else 99))
    for arch, model, loss in keys:
        g = ctx.group(arch, model, loss)
        for task in tasks_of(arch):
            k = len(LABELS[task]); mi = MIN_IDX[task]
            per = {v: {"macro": [], "min": [], "acc": []} for v in ("full", "no46", "no53")}
            for r in g:
                p = ctx.pred(r)
                for v, excl in (("full", set()), ("no46", x46), ("no53", xall)):
                    q = p[~p.idx.isin(excl)]
                    f, acc = _f1s(q[f"true_{task}"].to_numpy(), q[f"pred_{task}"].to_numpy(), k)
                    per[v]["macro"].append(100 * f.mean()); per[v]["min"].append(100 * f[mi]); per[v]["acc"].append(100 * acc)
            rec = {"model": model, "setting": arch, "task": task, "method": loss, "n_seeds": len(g), "hardware": ctx.hardware(g)}
            for v in per:
                for mtr in ("macro", "min", "acc"):
                    rec[f"{mtr}_{v}_mean"] = np.mean(per[v][mtr]); rec[f"{mtr}_{v}_sd"] = sd1(per[v][mtr])
            rec["delta_macro_no46"] = rec["macro_no46_mean"] - rec["macro_full_mean"]; rec["delta_macro_no53"] = rec["macro_no53_mean"] - rec["macro_full_mean"]
            rec["delta_min_no46"] = rec["min_no46_mean"] - rec["min_full_mean"]; rec["delta_min_no53"] = rec["min_no53_mean"] - rec["min_full_mean"]
            rows.append(rec)
    df = pd.DataFrame(rows)
    view = df[["model", "setting", "task", "method", "n_seeds"]].copy()
    for v in ("full", "no46", "no53"):
        view[f"macro {v}"] = [f"{a:.2f} ± {b:.2f}" if b == b else f"{a:.2f}" for a, b in zip(df[f"macro_{v}_mean"], df[f"macro_{v}_sd"])]
    view["Δmacro no46"] = df.delta_macro_no46.round(2); view["Δmacro no53"] = df.delta_macro_no53.round(2)
    view["min full"] = df.min_full_mean.round(2); view["Δmin no46"] = df.delta_min_no46.round(2); view["Δmin no53"] = df.delta_min_no53.round(2)
    write(df, out, "T19_dedup", "T19. Test đầy đủ vs test đã loại trùng")
    n53 = 3166 - len(xall)
    hwl = ("- Toàn RTX 3090: seed 42-44 = run __hw3090, seed 45-46 = run chính; ViSoBERT (tokenizer lỗi) không có. Bản lẫn máy: T19_dedup_mixed.\n"
           if ctx.hw_mode == "3090" else "")
    (out / f"T19_dedup{OUT_SFX}.md").write_text(
        "# T19. Test đầy đủ (3,166) vs loại 46 câu trùng train (no46, 3,120) vs loại thêm câu trùng dev (no53, "
        f"{n53:,})\n\n" + view.to_markdown(index=False) +
        f"\n\n- 46 câu test trùng train sau chuẩn hoá mạnh (data/interim/test_overlap_ids.json); {len(x7)} câu test trùng dev (T19b);"
        f" {len(x46 & x7)} câu thuộc cả hai → no53 loại {len(xall)} câu.\n- mean ± SD ddof = 1 trên các seed; min = F1 Neutral / Other.\n" + hwl, encoding="utf-8")
    dt.to_csv(out / "T19b_dev_test_duplicates.csv", index=False, encoding="utf-8-sig")
    (out / "T19b_dev_test_duplicates.md").write_text("# T19b. 7 cặp câu trùng dev–test (chuẩn hoá mạnh; 0 cặp trùng chính xác)\n\n" + dt.to_markdown(index=False) +
                                                    "\n\nNhãn 0..2 sentiment = Tiêu cực/Trung lập/Tích cực; topic 0..3 = Giảng viên/CTĐT/CSVC/Khác.\n", encoding="utf-8")
    return df


# ---------------------------------------------------------------- T20 relabel
R1_DESC = {
    "kappa_sentiment_rows": "κ sentiment (dòng có đủ nhãn)", "n_rows_complete_sentiment": "số dòng có đủ nhãn sentiment",
    "raw_agree_sentiment_pct": "% đồng thuận thô sentiment", "kappa_topic_rows": "κ topic (dòng có đủ nhãn)",
    "n_rows_complete_topic": "số dòng có đủ nhãn topic", "raw_agree_topic_pct": "% đồng thuận thô topic",
    "kappa_sentiment_unique": "κ sentiment (câu khác nhau)", "kappa_topic_unique": "κ topic (câu khác nhau)", "n_unique_complete": "số câu khác nhau có đủ nhãn",
    "neutral_err_keep": "Neutral sai: giữ nhãn gốc", "neutral_err_consensus_diff": "Neutral sai: đồng thuận khác nhãn gốc", "neutral_err_disagree": "Neutral sai: bất đồng",
    "neutral_err_diff_to_positive": "Neutral sai, đồng thuận khác: → Positive", "neutral_err_diff_to_negative": "Neutral sai, đồng thuận khác: → Negative",
    "neutral_consensus_eq_model": "Neutral: đồng thuận khác trùng dự đoán mô hình", "neutral_consensus_n": "Neutral: số câu đồng thuận khác",
    "other_consensus_eq_model": "Other: đồng thuận khác trùng dự đoán mô hình", "other_consensus_n": "Other: số câu đồng thuận khác",
    "other_err_n": "Other sai: số dòng có đủ nhãn", "other_err_keep": "Other sai: giữ nhãn gốc", "other_err_consensus_diff": "Other sai: đồng thuận khác nhãn gốc",
    "other_err_disagree": "Other sai: bất đồng", "ctrl_neutral_keep": "Đối chứng Neutral: giữ nhãn gốc", "ctrl_neutral_n": "Đối chứng Neutral: n",
    "ctrl_other_keep": "Đối chứng Other: giữ nhãn gốc", "ctrl_other_n": "Đối chứng Other: n",
    "dup_both_annotators_identical": "6 câu lặp: mỗi người gán giống hệt 2 lần", "dup_n": "số câu lặp",
}


def t20(ctx, out):
    r1p = out / "relabel1_analysis.csv"; r2p = out / "relabel2_analysis.csv"
    sp1 = out / "relabel1_supervisor_check" / "relabel1_analysis.csv"  # bản 15:12 UTC (độ nhạy; Sai khác 2026-11-29 15:01)
    v1512 = pd.read_csv(sp1, encoding="utf-8-sig").set_index("metric")["value"] if sp1.exists() else pd.Series(dtype=object)
    rows = []
    if r1p.exists():
        r1 = pd.read_csv(r1p, encoding="utf-8-sig")
        for _, q in r1.iterrows():
            rows.append({"round": "đợt 1 (122 dòng / 116 câu; nhóm lỗi + đối chứng)", "metric": q.metric, "mô tả": R1_DESC.get(q.metric, ""),
                         "value": q.value, "value_ban_1512_do_nhay": v1512.get(q.metric, ""), "expected_REVISION_PLAN": q.expected, "status": q.status})
    else:
        rows.append({"round": "đợt 1", "metric": "-", "value": "chưa chạy 08c --round 1"})
    if r2p.exists():
        r2 = pd.read_csv(r2p, encoding="utf-8-sig")
        for _, q in r2.iterrows():
            rows.append({"round": "đợt 2 (190 dòng; mẫu ngẫu nhiên phân tầng)", **{k: q[k] for k in r2.columns}})
    else:
        for mtr in ("κ sentiment / topic", "% đồng thuận thô", "tỉ lệ 'đồng thuận khác nhãn gốc' có trọng số tầng (toàn test) + CI 95% bootstrap phân tầng",
                    "ổn định theo thời gian (10 câu lặp)", "độ nhạy F1 có trọng số tầng (hai chiều), mọi mô hình/phương pháp"):
            rows.append({"round": "đợt 2 (190 dòng; mẫu ngẫu nhiên phân tầng)", "metric": mtr, "value": "chờ phiếu", "status": "chờ phiếu"})
    sp = out / "relabel2_sensitivity.csv"
    if sp.exists():  # độ nhạy đợt 2 (08c --round 2): relabel2_sensitivity.csv = toàn 3090; *_mixed = run không hậu tố như cũ
        for src, nm_, hwtxt in ((sp, "T20b_relabel2_sensitivity", "Run toàn RTX 3090 (08c --hardware 3090): seed 42-44 = run __hw3090, seed 45-46 = run chính."),
                                (out / "relabel2_sensitivity_mixed.csv", "T20b_relabel2_sensitivity_mixed", "Bản lẫn máy (run không hậu tố: s42-44 RTX 4060, s45-46 RTX 3090), để đối chiếu.")):
            if not src.exists():
                continue
            s = pd.read_csv(src, encoding="utf-8-sig")
            write(s, out, nm_, "T20b. Độ nhạy đợt 2: F1 có trọng số tầng trên mẫu ngẫu nhiên, nhãn gốc vs nhãn đồng thuận (bất đồng giữ nhãn gốc)",
                  notes=[hwtxt, "Chỉ trên 180 câu ngẫu nhiên phân tầng (trọng số N/n); hai chiều (đúng→sai và sai→đúng đều tính). Từng run: relabel2_sensitivity_per_run.csv."])
    df = pd.DataFrame(rows)
    bad = int((df.get("status") == "MISMATCH").sum()) if "status" in df else 0
    write(df, out, "T20_relabel", "T20. Gán nhãn lại: đợt 1 (mô tả lại) và đợt 2 (ngẫu nhiên phân tầng)",
          notes=["Đợt 1 tính từ phiếu CHÍNH THỨC (PROTOCOL_REVISION, Sai khác 2026-11-29 15:01): A = phiếu A bản project (lưu 04/11 17:09 UTC, hoàn chỉnh), B = phiếu B."
                 " Cột value_ban_1512_do_nhay: cùng chỉ số tính từ bản A 15:12 UTC chưa hoàn chỉnh (phân tích độ nhạy; so sánh chi tiết ở T20c).",
                 f"Đợt 1: {bad} chỉ số MISMATCH so với giá trị kỳ vọng ở REVISION_PLAN R2.8. Nguyên nhân đã xác định: giá trị kỳ vọng được tính từ bản A 15:12 UTC"
                 " (bản đó khớp 28/28; relabel1_supervisor_check/). Không chỉnh giá trị kỳ vọng.",
                 "Đợt 1 KHÔNG phải mẫu ngẫu nhiên (câu mô hình sai + đối chứng), chỉ mô tả; không suy rộng cho toàn test.",
                 "Đợt 2: chạy lại bằng lệnh ở cuối docs/REVISION_RESULTS.md khi có 2 phiếu đã điền."])
    return df


def t20c(ctx, out):
    """So sánh 2 bản phiếu A đợt 1 (chính thức 17:09 UTC vs 15:12 UTC), cùng phiếu B. Dùng hàm đọc/ghép/phân loại của 08c."""
    sp = importlib.util.spec_from_file_location("r08c", ctx.root / "scripts" / "08c_relabel_analysis.py")
    L = importlib.util.module_from_spec(sp); sp.loader.exec_module(L)
    L.SRC.update(mode=OPT["relabel_source"], relabel_dir=str(ctx.root / OPT["relabel_dir"]))
    filled = ctx.root / "paper_assets" / "relabel" / "filled"
    V = {"chính thức (17:09 UTC)": L.load_round(ctx.root, filled, 1, "AB", "official"),
         "15:12 UTC (độ nhạy)": L.load_round(ctx.root, filled, 1, "AB", "v1512")}
    (vo, mo), (vs, msup) = V.items()
    # A. κ và đồng thuận thô
    rowsA = []
    common = set(mo[(mo.sent_A != "") & (mo.topic_A != "")].STT) & set(msup[(msup.sent_A != "") & (msup.topic_A != "")].STT)
    for scope, filt in (("mọi dòng đủ nhãn của bản đó", None), (f"{len(common)} dòng đủ nhãn ở cả hai bản", common)):
        for task in ("sentiment", "topic"):
            rec = {"part": "A. κ (A vs B)", "scope": scope, "task": task}
            for lab, m in V.items():
                d = m if filt is None else m[m.STT.isin(filt)]
                k, n, raw = L.kappa_block(d, task)
                rec[f"kappa [{lab}]"] = k; rec[f"n [{lab}]"] = n; rec[f"raw_agree_pct [{lab}]"] = raw
            rec["delta_kappa"] = rec[f"kappa [{vo}]"] - rec[f"kappa [{vs}]"]
            rowsA.append(rec)
    # B. phân loại đồng thuận theo nhóm
    rowsB = []
    groups = [("Neutral – mô hình sai", "lỗi", "Trung lập", "sentiment", "nhãn cảm xúc gốc"), ("Other – mô hình sai", "lỗi", "Khác", "topic", "nhãn chủ đề gốc"),
              ("Neutral – đối chứng", "đối chứng", "Trung lập", "sentiment", "nhãn cảm xúc gốc"), ("Other – đối chứng", "đối chứng", "Khác", "topic", "nhãn chủ đề gốc")]
    for gname, nhom, lop, task, oc in groups:
        rec = {"part": "B. phân loại theo nhóm", "group": gname, "task": task}
        for lab, m in V.items():
            sub = m[(m["nhóm"] == nhom) & (m["lớp"] == lop)]
            d = L.classify(sub, task, oc); vc = d.cat.value_counts()
            for c in ("giữ nhãn gốc", "đồng thuận khác nhãn gốc", "bất đồng"):
                rec[f"{c} [{lab}]"] = int(vc.get(c, 0))
            rec[f"thiếu nhãn [{lab}]"] = len(sub) - len(d); rec[f"n [{lab}]"] = len(sub)
        rowsB.append(rec)
    # C. mọi dòng mà nhãn của A khác giữa hai bản
    rowsC = []
    x = mo.merge(msup[["STT", "sent_A", "topic_A"]], on="STT", suffixes=("", "_1512"))
    for _, r in x[(x.sent_A != x.sent_A_1512) | (x.topic_A != x.topic_A_1512)].sort_values("STT").iterrows():
        task = "sentiment" if r["lớp"] == "Trung lập" else "topic"
        oc = "nhãn cảm xúc gốc" if task == "sentiment" else "nhãn chủ đề gốc"
        cat = lambda a, b, o: "thiếu nhãn" if (a == "" or b == "") else ("bất đồng" if a != b else ("giữ nhãn gốc" if a == o else "đồng thuận khác nhãn gốc"))
        aa, aa0, bb = (r.sent_A, r.sent_A_1512, r.sent_B) if task == "sentiment" else (r.topic_A, r.topic_A_1512, r.topic_B)
        rowsC.append({"part": "C. dòng đổi nhãn", "STT": int(r.STT), "idx": int(r.idx), "nhóm": r["nhóm"], "lớp": r["lớp"],
                      "đổi ở": "; ".join(k for k, ch in (("cảm xúc", r.sent_A != r.sent_A_1512), ("chủ đề", r.topic_A != r.topic_A_1512)) if ch),
                      "cảm xúc gốc": L.norm(r["nhãn cảm xúc gốc"]), "chủ đề gốc": L.norm(r["nhãn chủ đề gốc"]),
                      "mô hình dự đoán": L.norm(r["nhãn mô hình dự đoán nhiều nhất"]),
                      "A cảm xúc 15:12": r.sent_A_1512 or "(trống)", "A cảm xúc chính thức": r.sent_A or "(trống)", "B cảm xúc": r.sent_B,
                      "A chủ đề 15:12": r.topic_A_1512 or "(trống)", "A chủ đề chính thức": r.topic_A or "(trống)", "B chủ đề": r.topic_B,
                      "nhiệm vụ xét của nhóm": task, "phân loại 15:12": cat(aa0, bb, L.norm(r[oc])), "phân loại chính thức": cat(aa, bb, L.norm(r[oc])),
                      "A chính thức = B (chủ đề)": r.topic_A == r.topic_B, "A 15:12 = B (chủ đề)": r.topic_A_1512 == r.topic_B})
    A, Bd, C = pd.DataFrame(rowsA), pd.DataFrame(rowsB), pd.DataFrame(rowsC)
    df = pd.concat([A, Bd, C], ignore_index=True)
    notes = ["Bản chính thức: phiếu A bản project (lưu 04/11 17:09 UTC). Bản độ nhạy: phiếu A lưu 15:12 UTC (bản giảng viên giữ; trống 105 ô mức chắc chắn và STT 58). B như nhau (trùng từng byte)."
             " PROTOCOL_REVISION, Sai khác 2026-11-29 15:01.",
             "A: κ Cohen (A vs B) như 08c; dòng thứ hai chỉ tính trên các dòng đủ nhãn ở cả hai bản (bỏ STT 58), để tách tác động của các nhãn chủ đề đổi.",
             "B: định nghĩa như 08c (nhóm Neutral xét cảm xúc, nhóm Other xét chủ đề; dòng thiếu nhãn bị loại).",
             "C: mọi dòng có nhãn cảm xúc/chủ đề của A khác nhau giữa hai bản (không tính mức chắc chắn và các cột Có/Không)."]
    write(df, out, "T20c_relabel1_versions", "T20c. Đợt 1: so sánh bản phiếu A chính thức (17:09 UTC) với bản 15:12 UTC", notes=notes)
    _md_parts(out, "T20c_relabel1_versions",
              [("A. κ (A vs B)", A, [c for c in A.columns if c != "part"]),
               ("B. Phân loại đồng thuận theo nhóm", Bd, [c for c in Bd.columns if c != "part"]),
               ("C. Các dòng A đổi nhãn (kèm nhãn B, nhãn gốc, dự đoán mô hình)", C, ["STT", "idx", "nhóm", "lớp", "đổi ở", "cảm xúc gốc", "chủ đề gốc", "mô hình dự đoán",
                                                                                     "A cảm xúc 15:12", "A cảm xúc chính thức", "B cảm xúc", "A chủ đề 15:12", "A chủ đề chính thức", "B chủ đề",
                                                                                     "nhiệm vụ xét của nhóm", "phân loại 15:12", "phân loại chính thức"])],
              "T20c. Đợt 1: so sánh bản phiếu A chính thức (17:09 UTC) với bản 15:12 UTC")
    print(A.to_string(index=False)); print(Bd.to_string(index=False)); print(C.drop(columns=["part"]).to_string(index=False))
    return df


TABLES = ["T11", "T11b", "T12", "T13", "T14", "T15", "T16", "T17", "T18", "T19", "T20", "T20c"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--out_dir", default="paper_assets/revision")
    ap.add_argument("--tag", default="s42-46", help="tag file T_sig_* / T13_variance_* của 5 seed")
    ap.add_argument("--only", nargs="*", default=None, choices=TABLES)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--n_hier", type=int, default=10000)
    ap.add_argument("--hardware", choices=HWS.HARDWARE, default="3090", help="run chính cho T11, T12, T13, T15, T19 (xem docstring)")
    ap.add_argument("--audit_dir", default="audit/idx_only", help="table2_check.csv, dup_dev_test_detail.csv (scripts/audit/a04, a02; chỉ idx)")
    ap.add_argument("--relabel_source", choices=["auto", "xlsx", "csv"], default="auto",
                    help="T20c: phiếu .xlsx (project gốc) hay relabel/round1_labels.csv; auto: xlsx nếu có paper_assets/relabel/relabel_key.xlsx")
    ap.add_argument("--relabel_dir", default="relabel")
    a = ap.parse_args()
    rsrc = a.relabel_source if a.relabel_source != "auto" else ("xlsx" if (project_root() / "paper_assets" / "relabel" / "relabel_key.xlsx").exists() else "csv")
    OPT.update(audit_dir=a.audit_dir, relabel_source=rsrc, relabel_dir=a.relabel_dir)
    global OUT_SFX
    root = project_root(); out = root / a.out_dir
    ctx_mixed = Ctx(root, a.runs_dir, "mixed")
    ctx_hw = ctx_mixed if a.hardware == "mixed" else Ctx(root, a.runs_dir, a.hardware)
    if ctx_hw.dropped:
        print(f"--hardware {a.hardware}: bỏ {len(ctx_hw.dropped)} run không có bản 3090 (s42-44): {sorted({n.split('__')[1] for n in ctx_hw.dropped})}")
    todo = a.only or TABLES
    for t in todo:
        ctx = ctx_hw if t in HW_TABLES else ctx_mixed
        OUT_SFX = "_mixed" if (a.hardware == "mixed" and t in HW_TABLES) else ""
        print(f"===== {t} (run: {ctx.hw_mode}{', ghi *' + OUT_SFX if OUT_SFX else ''}) =====")
        {"T11": lambda: t11(ctx, out), "T11b": lambda: t11b(ctx, out), "T12": lambda: t12(ctx, out, a.tag), "T13": lambda: t13(ctx, out, a.tag),
         "T14": lambda: t14(ctx, out, a.n_perm, a.n_hier), "T15": lambda: t15(ctx, out, a.n_perm, a.n_hier), "T16": lambda: t16(ctx, out),
         "T17": lambda: t17(ctx, out), "T18": lambda: t18(ctx, out), "T19": lambda: t19(ctx, out), "T20": lambda: t20(ctx, out), "T20c": lambda: t20c(ctx, out)}[t]()


if __name__ == "__main__":
    main()
