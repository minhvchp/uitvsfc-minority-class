"""Q4 (PROTOCOL_REVISION, Sai khác 2026-11-29 12:56): so sánh CÙNG phần cứng (RTX 3090). CHỈ đọc runs/, CHỈ ghi paper_assets/revision/.

  T15b_gamma_beta_3090  lưới γ/β (3090, s42-44) so với mặc định __hw3090 và CE __hw3090; chọn lại trên dev (hoà → mặc định);
                        test 5 seed toàn 3090 (s42-44 __hw3090 + s45-46 run chính, vốn chạy trên 3090) + kiểm định vs CE và chọn vs mặc định.
  T16b_scarcity_3090    tập con train (3090, s42-44) so với mốc đầy đủ __hw3090 (3090, s42-44), Δ ghép cặp theo seed.
  T17b_variance_3way    phân rã phương sai phương pháp × seed × phần cứng trên các cấu hình có đủ 2 máy (s42-44):
                        MT PhoBERT-v2 CE/focal/CB (3 × 3 × 2) và ST CE (seed × phần cứng); + ANOVA phương pháp-vs-seed riêng từng máy (như T13).
  T17c_hw_full          (Q5, Sai khác 2026-12-01 07:33) đủ 21 cấu hình huấn luyện × seed 42-44, RTX 4060 (run gốc) vs RTX 3090 (__hw3090):
                        A từng cặp cùng seed; B theo cấu hình; C theo task (Wilcoxon một mẫu trên Δ TB theo cấu hình, mô tả);
                        D phân rã phương pháp × seed × máy (như T17b) cho mọi setting + phương pháp-vs-seed riêng từng máy.
Kiểm định (ngoài họ Holm, p không hiệu chỉnh): randomization 10.000 (RNG 54335/54336) + bootstrap phân cấp 10.000 (RNG 20261205/20261206), thuật toán 07b.
--hardware 3090 (mặc định; Q5): nhóm "toàn 3090" (s42-44 __hw3090 + s45-46 run chính) đối chiếu với hw_select (14 --hardware 3090).
  Các bảng của script này định nghĩa trên RTX 3090 (T15b, T16b) hoặc so 2 máy (T17b, T17c); bản lẫn máy là T15/T16/T17 của script 14.
Cách chạy: python scripts/18_hw_controlled_tables.py [--only T15b T16b T17b T17c]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import wilcoxon

from src.config import project_root

_spec = importlib.util.spec_from_file_location("rev14", Path(__file__).resolve().parent / "14_revision_tables.py")
R = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(R)
EN, MINORITY = R.EN, R.MINORITY
S3 = {42, 43, 44}
HW = "hw3090"
HWCTX = None  # Ctx --hardware 3090 (đặt trong main) để đối chiếu nhóm "toàn 3090" với hw_select


def g3090(ctx, arch, model, loss, suf):
    """Nhóm run toàn RTX 3090. suf = HW (mặc định): s42-44 __hw3090 + s45-46 run chính; suf khác: run lưới/tập con."""
    g = ctx.group(arch, model, loss, HW) + ctx.group(arch, model, loss, "", seeds={45, 46}) if suf == HW else ctx.group(arch, model, loss, suf)
    if suf == HW and HWCTX is not None:
        assert {r.run_name for r in g} == {r.run_name for r in HWCTX.group(arch, model, loss)}, (arch, model, loss)
    g = sorted(g, key=lambda r: r.seed)
    bad = [r.run_name for r in g if ctx.gpu(r) != "3090"]
    assert not bad, f"run không phải 3090: {bad}"
    return g


def minF1(r, task, split="test"):
    return R.task_metrics(r, task, split)[f"F1_{EN[MINORITY[task]]}"]


# ---------------------------------------------------------------- T15b
def t15b(ctx, out, n_perm, n_hier, rp, rh):
    grid = [("focal", "γ", v, HW if v == 2.0 else f"g{v:g}") for v in (0.5, 1.0, 2.0, 3.0)] + \
           [("cb", "β", v, HW if v == 0.9999 else f"b{v:g}") for v in (0.999, 0.9999, 0.99999)] + [("ce", "-", np.nan, HW)]
    T15_CHOICE = {"focal": 1.0, "cb": 0.999}  # T15 (mốc mặc định trên 4060)
    DEFAULT = {"focal": 2.0, "cb": 0.9999}
    rows = []
    for loss, pname, v, suf in grid:
        g = [r for r in g3090(ctx, "multitask", "phobert-v2", loss, suf) if r.seed in S3]
        rec = {"part": "A. lưới, toàn 3090 (seed 42-44)", "method": loss, "param": pname, "value": v, "default": suf == HW and loss != "ce",
               "run_group": f"multitask__phobert-v2__{loss}__s42-44" + (f"__{suf}"), "n_seeds": len(g), "hardware": ctx.hardware(g),
               "dev_mean2": np.mean([R.dev_mean2(r) for r in g]), "dev_mean2_sd": R.sd1([R.dev_mean2(r) for r in g])}
        for split in ("dev", "test"):
            for task in ("sentiment", "topic"):
                vals = [R.task_metrics(r, task, split) for r in g]
                rec[f"{split}_{task}_macro"] = R.ms([x["macro_f1"] for x in vals])
                rec[f"{split}_{task}_minF1"] = R.ms([x[f"F1_{EN[MINORITY[task]]}"] for x in vals])
        if loss != "ce":  # mốc mặc định cũ (4060) để đối chiếu với T15
            o = ctx.group("multitask", "phobert-v2", loss, "", seeds=S3) if suf == HW else []
            rec["dev_mean2_default_4060"] = np.mean([R.dev_mean2(r) for r in o]) if o else np.nan
        rows.append(rec)
    a = pd.DataFrame(rows)
    a["chosen_3090"] = False; a["chosen_T15"] = False
    for loss, g in a[a.method != "ce"].groupby("method"):
        best = sorted(((round(r.dev_mean2, 8), r.default, i) for i, r in g.iterrows()), reverse=True)[0]
        a.loc[best[2], "chosen_3090"] = True
        a.loc[g.index[np.isclose(g.value, T15_CHOICE[loss])], "chosen_T15"] = True
    a["dev_gap_to_chosen"] = [r.dev_mean2 - a[(a.method == r.method) & a.chosen_3090].dev_mean2.iloc[0] if r.method != "ce" else np.nan for _, r in a.iterrows()]
    same = {loss: bool(a[(a.method == loss) & a.chosen_3090].value.iloc[0] == T15_CHOICE[loss]) for loss in ("focal", "cb")}
    for loss in ("focal", "cb"):
        c3 = a[(a.method == loss) & a.chosen_3090].value.iloc[0]
        print(f"[T15b] {loss}: chọn trên dev 3090 = {c3:g}; T15 = {T15_CHOICE[loss]:g} -> {'GIỐNG' if same[loss] else 'KHÁC'}")
    # B/C: test, toàn 3090, so với CE 3090 (5 seed) và chọn vs mặc định
    ce = g3090(ctx, "multitask", "phobert-v2", "ce", HW)
    rows, tests = [], []
    for loss in ("focal", "cb"):
        c3 = float(a[(a.method == loss) & a.chosen_3090].value.iloc[0])
        vals = sorted({T15_CHOICE[loss], c3, DEFAULT[loss]}, key=lambda x: (x != DEFAULT[loss], x))
        groups = {}
        for v in vals:
            suf = HW if v == DEFAULT[loss] else f"{'g' if loss == 'focal' else 'b'}{v:g}"
            groups[v] = g3090(ctx, "multitask", "phobert-v2", loss, suf)
            which = "; ".join(w for w, ok in (("mặc định", v == DEFAULT[loss]), ("chọn T15", v == T15_CHOICE[loss]), ("chọn lại 3090", v == c3)) if ok)
            for task in ("sentiment", "topic"):
                g = groups[v]
                rows.append({"part": "B. test, toàn 3090", "method": loss, "param": "γ" if loss == "focal" else "β", "value": v, "which": which, "task": task,
                             "n_seeds": len(g), "seeds": ",".join(str(r.seed) for r in g), "hardware": ctx.hardware(g),
                             "macro_f1": R.ms([R.task_metrics(r, task)["macro_f1"] for r in g]), "minority_F1": R.ms([minF1(r, task) for r in g]),
                             "dev_mean2": R.ms([R.dev_mean2(r) for r in g])})
                for kind in ("macro", "minority"):
                    res = R.compare_pairs(R.make_pairs(ctx, ce, g, task), task, kind, rp[kind], rh[kind], n_perm, n_hier)
                    tests.append({"part": "C. so sánh, toàn 3090 (ngoài họ Holm)", "method": loss, "comparison": f"{loss} {v:g} ({which}) − CE", "task": task,
                                  "metric": "macro_f1" if kind == "macro" else f"F1_{EN[MINORITY[task]]}", **res})
                    print(f"[T15b] {tests[-1]['comparison']} {task} {kind}: Δ={res['delta_obs_pp']:+.2f} p_rand={res['p_rand']:.4f} p_hier={res['p_hier']:.4f}")
        for v in vals:
            if v == DEFAULT[loss]:
                continue
            for task in ("sentiment", "topic"):
                for kind in ("macro", "minority"):
                    res = R.compare_pairs(R.make_pairs(ctx, groups[DEFAULT[loss]], groups[v], task), task, kind, rp[kind], rh[kind], n_perm, n_hier)
                    tests.append({"part": "C. so sánh, toàn 3090 (ngoài họ Holm)", "method": loss, "comparison": f"{loss} {v:g} − mặc định {DEFAULT[loss]:g}", "task": task,
                                  "metric": "macro_f1" if kind == "macro" else f"F1_{EN[MINORITY[task]]}", **res})
                    print(f"[T15b] {tests[-1]['comparison']} {task} {kind}: Δ={res['delta_obs_pp']:+.2f} p_rand={res['p_rand']:.4f} p_hier={res['p_hier']:.4f}")
    b = pd.DataFrame(rows); c = pd.DataFrame(tests)
    df = pd.concat([a, b, c], ignore_index=True)
    notes = ["A: mọi giá trị lưới và mốc mặc định/CE đều trên RTX 3090, seed 42-44 (mặc định và CE = run __hw3090 của Q4). Chọn theo dev macro-F1 TB 2 task, TB 3 seed (hoà → mặc định), đúng quy tắc T15."
             f" Kết quả chọn lại: focal γ = {a[(a.method == 'focal') & a.chosen_3090].value.iloc[0]:g} ({'giống' if same['focal'] else 'KHÁC'} T15: γ = 1),"
             f" CB β = {a[(a.method == 'cb') & a.chosen_3090].value.iloc[0]:g} ({'giống' if same['cb'] else 'KHÁC'} T15: β = 0.999). dev_mean2_default_4060: mốc mặc định cũ mà T15 đã dùng.",
             "B: 5 seed toàn 3090 = s42-44 __hw3090 (Q4, code_hash 1d71ffefb5) + s45-46 run chính (Q1, 00228e6fd5; mã huấn luyện như nhau); giá trị lưới chỉ có s42-44 thì n_seeds = 3.",
             "C: Δ = vế trái − vế phải, ghép theo seed; randomization 10.000 (RNG 54335/54336) + bootstrap phân cấp 10.000 (RNG 20261205/20261206); p KHÔNG hiệu chỉnh, ngoài họ Holm."]
    R.write(df, out, "T15b_gamma_beta_3090", "T15b. Lưới γ/β so với mặc định và CE, cùng RTX 3090", notes=notes)
    R._md_parts(out, "T15b_gamma_beta_3090",
                [("A. Lưới, toàn 3090 (seed 42-44)", a, ["method", "param", "value", "default", "hardware", "dev_mean2", "dev_gap_to_chosen", "dev_mean2_default_4060", "dev_sentiment_macro", "dev_topic_macro",
                                                          "test_sentiment_macro", "test_topic_macro", "test_sentiment_minF1", "test_topic_minF1", "chosen_3090", "chosen_T15"]),
                 ("B. Test, toàn 3090", b, ["method", "value", "which", "task", "n_seeds", "seeds", "macro_f1", "minority_F1", "dev_mean2"]),
                 ("C. So sánh, toàn 3090 (ngoài họ Holm)", c, ["comparison", "task", "metric", "n_seeds", "delta_obs_pp", "p_rand", "hier_ci95_lo_pp", "hier_ci95_hi_pp", "p_hier", "p_welch"])],
                "T15b. Lưới γ/β so với mặc định và CE, cùng RTX 3090")
    return df


# ---------------------------------------------------------------- T16b
def t16b(ctx, out):
    old = pd.read_csv(out / "T16_scarcity.csv", encoding="utf-8-sig")
    rows = []
    for task in ("sentiment", "topic"):
        mn = EN[MINORITY[task]]
        base = {r.seed: r for r in g3090(ctx, task, "phobert-v2", "ce", HW) if r.seed in S3}
        conds = [("đầy đủ 3090 (s42-44)", HW, S3), ("đầy đủ 3090 (5 seed, tham khảo)", HW, None), ("tỉ lệ 3:1", "us3to1", S3), ("tỉ lệ 1:1", "us1to1", S3),
                 ("số lượng 50%", "minfrac0.5", S3), ("số lượng 25%", "minfrac0.25", S3)]
        for lab, suf, seeds in conds:
            g = [r for r in g3090(ctx, task, "phobert-v2", "ce", suf) if seeds is None or r.seed in seeds]
            cond_old = {"us3to1": "tỉ lệ 3:1", "us1to1": "tỉ lệ 1:1", "minfrac0.5": "số lượng 50%", "minfrac0.25": "số lượng 25%"}.get(suf, "đầy đủ (s42-44)")
            o = old[(old.task == task) & (old.condition == cond_old)].iloc[0]
            vals = {r.seed: R.task_metrics(r, task) for r in g}
            rec = {"task": task, "condition": lab, "n_train": int(o.n_train), "n_minority_train": int(o.n_minority_train), "max_class_over_minority": float(o.max_class_over_minority),
                   "n_seeds": len(g), "seeds": ",".join(str(s) for s in vals), "hardware": ctx.hardware(g)}
            for k in ("macro_f1", f"F1_{mn}", f"P_{mn}", f"R_{mn}"):
                v = [x[k] for x in vals.values()]
                rec[f"{k.replace(mn, 'min')}_mean"] = np.mean(v); rec[f"{k.replace(mn, 'min')}_sd"] = R.sd1(v)
            ps = sorted(set(vals) & set(base))
            for k, kk in ((f"F1_{mn}", "minF1"), ("macro_f1", "macro")):
                d = [vals[s][k] - R.task_metrics(base[s], task)[k] for s in ps]
                rec[f"delta_{kk}_vs_full3090_paired_mean"] = np.mean(d); rec[f"delta_{kk}_vs_full3090_paired_sd"] = R.sd1(d)
            # Δ so với mốc đầy đủ cũ (4060, s42-44) như T16; với tập con thì bằng đúng cột Δ của T16
            rec["delta_minF1_vs_full4060_T16"] = rec["F1_min_mean"] - float(old[(old.task == task) & (old.condition == "đầy đủ (s42-44)")].F1_min_mean.iloc[0])
            rec["delta_macro_vs_full4060_T16"] = rec["macro_f1_mean"] - float(old[(old.task == task) & (old.condition == "đầy đủ (s42-44)")].macro_f1_mean.iloc[0])
            if suf != HW:
                assert abs(rec["delta_minF1_vs_full4060_T16"] - float(o.delta_minF1_vs_full)) < 1e-9, (task, lab)
            rows.append(rec)
    df = pd.DataFrame(rows)
    view = df[["task", "condition", "n_train", "n_minority_train", "max_class_over_minority", "n_seeds", "hardware"]].copy()
    for k in ("F1_min", "R_min", "macro_f1"):
        view[k] = [f"{m:.2f} ± {s:.2f}" for m, s in zip(df[f"{k}_mean"], df[f"{k}_sd"])]
    view["Δ F1_min vs đầy đủ 3090 (ghép seed)"] = [f"{m:+.2f} ± {s:.2f}" if s == s else f"{m:+.2f}" for m, s in zip(df.delta_minF1_vs_full3090_paired_mean, df.delta_minF1_vs_full3090_paired_sd)]
    view["Δ macro vs đầy đủ 3090 (ghép seed)"] = [f"{m:+.2f} ± {s:.2f}" if s == s else f"{m:+.2f}" for m, s in zip(df.delta_macro_vs_full3090_paired_mean, df.delta_macro_vs_full3090_paired_sd)]
    view["Δ F1_min vs đầy đủ 4060 (T16)"] = df.delta_minF1_vs_full4060_T16.map(lambda x: f"{x:+.2f}")
    view["Δ macro vs đầy đủ 4060 (T16)"] = df.delta_macro_vs_full4060_T16.map(lambda x: f"{x:+.2f}")
    R.write(df, out, "T16b_scarcity_3090", "T16b. Tập con train so với mốc đầy đủ, cùng RTX 3090, PhoBERT-v2 đơn nhiệm, CE")
    (out / "T16b_scarcity_3090.md").write_text(
        "# T16b. Tập con train so với mốc đầy đủ, cùng RTX 3090, PhoBERT-v2 đơn nhiệm, CE\n\n" + view.to_markdown(index=False, floatfmt=".2f", disable_numparse=True) +
        "\n\n- Mốc 'đầy đủ 3090 (s42-44)' = run __hw3090 của Q4; tập con = run Q2 (3090, s42-44). Δ ghép cặp theo seed: mean ± SD (ddof = 1) của 3 hiệu cùng seed.\n"
        "- Hai cột cuối là Δ của T16 (mốc đầy đủ cũ trên RTX 4060) để đối chiếu. Dòng 5 seed tham khảo = s42-44 __hw3090 + s45-46 run chính (3090); Δ ghép chỉ trên s42-44.\n"
        "- Mô tả, không kiểm định, không vào họ Holm. min = Neutral (sentiment) / Other (topic).\n", encoding="utf-8")
    return df


# ---------------------------------------------------------------- T17b
def anova3(Y):
    """Y[m, s, h], 1 quan sát/ô. Trả SS, df từng hạng (gồm tương tác) và thành phần phương sai mô hình cộng (gộp tương tác vào sai số)."""
    nM, nS, nH = Y.shape; gm = Y.mean()
    am, as_, ah = Y.mean((1, 2)) - gm, Y.mean((0, 2)) - gm, Y.mean((0, 1)) - gm
    ss = {"method": nS * nH * (am ** 2).sum(), "seed": nM * nH * (as_ ** 2).sum(), "hardware": nM * nS * (ah ** 2).sum(),
          "method×seed": nH * ((Y.mean(2) - gm - am[:, None] - as_[None, :]) ** 2).sum(),
          "method×hardware": nS * ((Y.mean(1) - gm - am[:, None] - ah[None, :]) ** 2).sum(),
          "seed×hardware": nM * ((Y.mean(0) - gm - as_[:, None] - ah[None, :]) ** 2).sum()}
    tot = ((Y - gm) ** 2).sum(); ss["method×seed×hardware"] = tot - sum(ss.values())
    df = {"method": nM - 1, "seed": nS - 1, "hardware": nH - 1, "method×seed": (nM - 1) * (nS - 1), "method×hardware": (nM - 1) * (nH - 1),
          "seed×hardware": (nS - 1) * (nH - 1), "method×seed×hardware": (nM - 1) * (nS - 1) * (nH - 1)}
    return ss, df, tot


def components(ss, df, mult):
    """Mô hình cộng y = μ + M + S + H + e (e gộp mọi tương tác); EMS cân bằng: E[MS_X] = σ²_e + mult[X]·σ²_X."""
    main = [k for k in mult]
    ss_e = sum(v for k, v in ss.items() if k not in main); df_e = sum(v for k, v in df.items() if k not in main)
    ms_e = ss_e / df_e
    out = {}
    for k in main:
        ms_k = ss[k] / df[k]
        out[k] = {"MS": ms_k, "F": ms_k / ms_e, "p": float(f_dist.sf(ms_k / ms_e, df[k], df_e)), "var": max(0.0, (ms_k - ms_e) / mult[k])}
    out["residual (tương tác)"] = {"MS": ms_e, "F": np.nan, "p": np.nan, "var": ms_e, "df": df_e}
    return out


def oneway(groups):
    """groups: list các vector theo seed (mỗi phương pháp 1 vector) -> như T13."""
    k = len(groups); S = len(groups[0]); means = np.array([np.mean(g) for g in groups]); gm = means.mean()
    ms_b = S * ((means - gm) ** 2).sum() / (k - 1); ms_w = sum(((np.asarray(g) - np.mean(g)) ** 2).sum() for g in groups) / (k * (S - 1))
    vm = max(0.0, (ms_b - ms_w) / S)
    return {"n_methods": k, "n_seeds": S, "between_method_range": means.max() - means.min(), "seed_range_mean": np.mean([np.ptp(g) for g in groups]),
            "var_method": vm, "var_seed": ms_w, "ratio_var_method_over_seed": vm / ms_w if ms_w > 0 else np.nan,
            "anova_F": ms_b / ms_w if ms_w > 0 else np.nan, "anova_p": float(f_dist.sf(ms_b / ms_w, k - 1, k * (S - 1))) if ms_w > 0 else np.nan}


def t17b(ctx, out):
    seeds = [42, 43, 44]; methods = ["ce", "focal", "cb"]
    rowsA, rowsB, rowsC = [], [], []
    settings = [("MT-sentiment", "multitask", "sentiment", methods), ("MT-topic", "multitask", "topic", methods),
                ("ST-sentiment", "sentiment", "sentiment", ["ce"]), ("ST-topic", "topic", "topic", ["ce"])]
    for setting, arch, task, mlist in settings:
        for kind in ("macro_f1", "minority_F1"):
            Y = np.empty((len(mlist), 3, 2))
            for i, m in enumerate(mlist):
                for j, s in enumerate(seeds):
                    for h, suf in enumerate(("", HW)):
                        r = ctx.find(arch, "phobert-v2", m, s, suf)
                        assert ctx.gpu(r) == ("4060" if suf == "" else "3090"), r.run_name
                        Y[i, j, h] = R.task_metrics(r, task)["macro_f1"] if kind == "macro_f1" else minF1(r, task)
            ss, df, tot = anova3(Y)
            if len(mlist) > 1:
                mult = {"method": 6, "seed": 6, "hardware": 9}
            else:  # chỉ CE: seed × phần cứng
                ss = {k: v for k, v in ss.items() if "method" not in k} | {"seed×hardware": ss["seed×hardware"] + ss["method×seed×hardware"]}
                df = {"seed": 2, "hardware": 1, "seed×hardware": 2}
                mult = {"seed": 2, "hardware": 3}
            comp = components(ss, df, mult)
            vt = sum(c["var"] for c in comp.values())
            for term in ss:
                rowsA.append({"setting": setting, "metric": kind, "term": term, "df": df[term], "SS": ss[term], "eta2_pct": 100 * ss[term] / tot})
            for term, c in comp.items():
                rowsB.append({"setting": setting, "metric": kind, "n_methods": len(mlist), "n_seeds": 3, "n_hw": 2, "component": term,
                              "MS": c["MS"], "F": c["F"], "p_F": c["p"], "var_component": c["var"], "sd_component": np.sqrt(c["var"]), "share_pct": 100 * c["var"] / vt if vt > 0 else np.nan})
            # mô tả trực tiếp
            sd_seed = np.mean([R.sd1(Y[i, :, h]) for i in range(len(mlist)) for h in range(2)])
            d_hw = np.abs(Y[:, :, 1] - Y[:, :, 0])
            rowsB.append({"setting": setting, "metric": kind, "n_methods": len(mlist), "n_seeds": 3, "n_hw": 2, "component": "(mô tả) SD seed TB trong (phương pháp, máy) | |Δ máy| TB cùng (phương pháp, seed) | Δ máy TB có dấu (3090 − 4060)",
                          "MS": np.nan, "F": np.nan, "p_F": np.nan, "var_component": np.nan, "sd_component": np.nan, "share_pct": np.nan,
                          "desc_sd_seed_mean": sd_seed, "desc_abs_delta_hw_mean": d_hw.mean(), "desc_abs_delta_hw_max": d_hw.max(), "desc_signed_delta_hw_mean": (Y[:, :, 1] - Y[:, :, 0]).mean()})
            if len(mlist) > 1:  # T13 riêng từng máy
                for hwlab, h in (("4060 (s42-44)", 0), ("3090 (s42-44)", 1)):
                    rowsC.append({"setting": setting, "metric": kind, "hardware": hwlab, **oneway([Y[i, :, h] for i in range(len(mlist))])})
                g5 = [[R.task_metrics(r, task)["macro_f1"] if kind == "macro_f1" else minF1(r, task) for r in g3090(ctx, arch, "phobert-v2", m, HW)] for m in mlist]
                rowsC.append({"setting": setting, "metric": kind, "hardware": "3090 (s42-46)", **oneway(g5)})
                rowsC.append({"setting": setting, "metric": kind, "hardware": "lẫn máy, T13-kiểu (s42-44 4060 + s45-46 3090)",
                              **oneway([[R.task_metrics(r, task)["macro_f1"] if kind == "macro_f1" else minF1(r, task) for r in ctx.group(arch, "phobert-v2", m)] for m in mlist])})
    A, B, C = pd.DataFrame(rowsA), pd.DataFrame(rowsB), pd.DataFrame(rowsC)
    C["seed_range_gt_method_range"] = C.seed_range_mean > C.between_method_range
    df = pd.concat([A.assign(part="A. ANOVA 3 yếu tố (đủ tương tác), η²"), B.assign(part="B. thành phần phương sai (mô hình cộng)"), C.assign(part="C. phương pháp vs seed riêng từng máy (như T13)")], ignore_index=True)
    notes = ["Cấu hình có đủ 2 máy: PhoBERT-v2 đa nhiệm CE/focal γ=2/CB β=0.9999 và đơn nhiệm CE, seed 42-44 trên RTX 4060 (run gốc) và RTX 3090 (__hw3090). XLM-R CE chỉ có s42 trên 3090 nên không vào.",
             "A: ANOVA 3 yếu tố không lặp (1 run/ô); hạng method×seed×hardware là phần dư. η² = SS/SS_tổng.",
             "B: mô hình cộng, coi phương pháp/seed/máy là yếu tố ngẫu nhiên, tương tác gộp vào phần dư: σ²_X = max(0, (MS_X − MS_dư)/(số run mỗi mức X)). Phần dư = nhiễu theo từng run (gồm seed×máy: cùng seed nhưng đổi máy ra quỹ đạo khác). Bậc tự do rất nhỏ (2/2/1 vs 12): chỉ để mô tả cỡ.",
             "C: σ²_method = max(0, (MS_b − MS_w)/S), σ²_seed = MS_w (ANOVA một yếu tố, như T13) với 3 phương pháp, tính riêng trên từng máy."]
    R.write(df, out, "T17b_variance_3way", "T17b. Phân rã phương sai: phương pháp × seed × phần cứng", notes=notes)
    Bv = B[~B.component.str.startswith("(mô tả)")]; Dv = B[B.component.str.startswith("(mô tả)")]
    R._md_parts(out, "T17b_variance_3way",
                [("A. ANOVA 3 yếu tố, η² (%)", A, ["setting", "metric", "term", "df", "SS", "eta2_pct"]),
                 ("B. Thành phần phương sai (mô hình cộng)", Bv, ["setting", "metric", "component", "MS", "F", "p_F", "var_component", "sd_component", "share_pct"]),
                 ("B'. Mô tả trực tiếp", Dv, ["setting", "metric", "desc_sd_seed_mean", "desc_abs_delta_hw_mean", "desc_abs_delta_hw_max", "desc_signed_delta_hw_mean"]),
                 ("C. Phương pháp vs seed riêng từng máy (3 phương pháp)", C, ["setting", "metric", "hardware", "n_seeds", "between_method_range", "seed_range_mean", "seed_range_gt_method_range",
                                                                               "var_method", "var_seed", "ratio_var_method_over_seed", "anova_F", "anova_p"])],
                "T17b. Phân rã phương sai: phương pháp × seed × phần cứng")
    return df


# ---------------------------------------------------------------- T17c (Q5)
TRAINED = [("phobert-v2", arch, loss) for arch in ("multitask", "sentiment", "topic") for loss in ("ce", "weighted_ce", "focal", "cb", "oversample")] + \
          [(m, "multitask", loss) for m in ("xlmr", "visobert-spm") for loss in ("ce", "focal", "cb")]
assert len(TRAINED) == 21


def t17c(ctx, out):
    seeds = [42, 43, 44]
    rowsA = []
    Ycache = {}
    for model, arch, loss in TRAINED:
        for task in R.tasks_of(arch):
            mn = EN[MINORITY[task]]
            for s in seeds:
                o = ctx.find(arch, model, loss, s, ""); h = ctx.find(arch, model, loss, s, HW)
                assert o is not None and h is not None, (model, arch, loss, s)
                assert ctx.gpu(o) == "4060" and ctx.gpu(h) == "3090", (o.run_name, h.run_name)
                mo, mh = R.task_metrics(o, task), R.task_metrics(h, task)
                x = ctx.pred(o)[["idx", f"pred_{task}"]].merge(ctx.pred(h)[["idx", f"pred_{task}"]], on="idx", suffixes=("_4060", "_3090"))
                assert len(x) == 3166
                rec = {"model": model, "setting": arch, "task": task, "method": loss, "seed": s, "run_4060": o.run_name, "run_3090": h.run_name,
                       "code_hash_4060": (o.env() or {}).get("code_hash"), "code_hash_3090": (h.env() or {}).get("code_hash"),
                       "best_epoch_4060": R._best_epoch(o), "best_epoch_3090": R._best_epoch(h), "dev_mean2_4060": R.dev_mean2(o), "dev_mean2_3090": R.dev_mean2(h)}
                for k, lab in (("macro_f1", "macro"), (f"F1_{mn}", "minF1"), ("acc", "acc")):
                    rec[f"{lab}_4060"] = mo[k]; rec[f"{lab}_3090"] = mh[k]; rec[f"delta_{lab}"] = mh[k] - mo[k]
                rec["pct_test_pred_differ"] = 100 * float((x[f"pred_{task}_4060"] != x[f"pred_{task}_3090"]).mean())
                rowsA.append(rec)
    A = pd.DataFrame(rowsA)
    assert A.groupby(["model", "setting", "method"]).ngroups == 21 and len(A[["model", "setting", "method", "seed"]].drop_duplicates()) == 63
    # B. theo (cấu hình, task)
    rowsB = []
    for (model, arch, loss, task), g in A.groupby(["model", "setting", "method", "task"], sort=False):
        rec = {"model": model, "setting": arch, "method": loss, "task": task, "n_seeds": len(g)}
        for lab in ("macro", "minF1"):
            rec[f"delta_{lab}_mean"] = g[f"delta_{lab}"].mean(); rec[f"abs_delta_{lab}_mean"] = g[f"delta_{lab}"].abs().mean()
            rec[f"sd_seed_{lab}_4060"] = R.sd1(g[f"{lab}_4060"]); rec[f"sd_seed_{lab}_3090"] = R.sd1(g[f"{lab}_3090"])
            rec[f"abs_delta_over_sd_seed_{lab}"] = rec[f"abs_delta_{lab}_mean"] / np.mean([rec[f"sd_seed_{lab}_4060"], rec[f"sd_seed_{lab}_3090"]])
        rec["pct_test_pred_differ_mean"] = g.pct_test_pred_differ.mean()
        rec["best_epoch_same"] = int((g.best_epoch_4060 == g.best_epoch_3090).sum())
        rowsB.append(rec)
    B = pd.DataFrame(rowsB)
    # C. theo task (mỗi cấu hình 1 giá trị = Δ TB 3 seed)
    rowsC = []
    for task, g in list(B.groupby("task")) + [("cả hai", B)]:
        gA = A if task == "cả hai" else A[A.task == task]
        rec = {"task": task, "n_config_task": len(g), "n_pairs": len(gA)}
        for lab in ("macro", "minF1"):
            d = g[f"delta_{lab}_mean"].to_numpy()
            rec[f"delta_{lab}_mean_over_configs"] = d.mean(); rec[f"n_configs_delta_{lab}_pos"] = int((d > 0).sum())
            rec[f"abs_delta_{lab}_mean_pairs"] = gA[f"delta_{lab}"].abs().mean(); rec[f"abs_delta_{lab}_max_pairs"] = gA[f"delta_{lab}"].abs().max()
            rec[f"sd_seed_{lab}_mean"] = np.mean(list(g[f"sd_seed_{lab}_4060"]) + list(g[f"sd_seed_{lab}_3090"]))
            rec[f"p_wilcoxon_{lab}"] = float(wilcoxon(d).pvalue) if task != "cả hai" else np.nan
        rec["pct_test_pred_differ_mean"] = gA.pct_test_pred_differ.mean()
        rowsC.append(rec)
    C = pd.DataFrame(rowsC)
    # D. phân rã phương pháp × seed × máy (như T17b) + phương pháp vs seed riêng từng máy
    rowsD, rowsE = [], []
    settings = [("PhoBERT-v2 MT-sentiment", "phobert-v2", "multitask", "sentiment"), ("PhoBERT-v2 MT-topic", "phobert-v2", "multitask", "topic"),
                ("PhoBERT-v2 ST-sentiment", "phobert-v2", "sentiment", "sentiment"), ("PhoBERT-v2 ST-topic", "phobert-v2", "topic", "topic"),
                ("XLM-R MT-sentiment", "xlmr", "multitask", "sentiment"), ("XLM-R MT-topic", "xlmr", "multitask", "topic"),
                ("ViSoBERT-spm MT-sentiment", "visobert-spm", "multitask", "sentiment"), ("ViSoBERT-spm MT-topic", "visobert-spm", "multitask", "topic")]
    for name, model, arch, task in settings:
        mlist = [l for (m, a, l) in TRAINED if m == model and a == arch]
        for kind, col in (("macro_f1", "macro"), ("minority_F1", "minF1")):
            Y = np.empty((len(mlist), 3, 2))
            for i, m in enumerate(mlist):
                for j, sd_ in enumerate(seeds):
                    q = A[(A.model == model) & (A.setting == arch) & (A.method == m) & (A.task == task) & (A.seed == sd_)].iloc[0]
                    Y[i, j, 0] = q[f"{col}_4060"]; Y[i, j, 1] = q[f"{col}_3090"]
            ss, df_, tot = anova3(Y)
            nM, nS, nH = Y.shape
            comp = components(ss, df_, {"method": nS * nH, "seed": nM * nH, "hardware": nM * nS})
            vt = sum(c["var"] for c in comp.values())
            rec = {"setting": name, "metric": kind, "n_methods": nM, "methods": ",".join(mlist)}
            for term in ss:
                rec[f"eta2_pct[{term}]"] = 100 * ss[term] / tot
            for term, c in comp.items():
                rec[f"share_pct[{term}]"] = 100 * c["var"] / vt if vt > 0 else np.nan
                rec[f"sd[{term}]"] = np.sqrt(c["var"])
                if term in ("method", "seed", "hardware"):
                    rec[f"p_F[{term}]"] = c["p"]
            rowsD.append(rec)
            for hwlab, hh in (("4060 (s42-44)", 0), ("3090 (s42-44)", 1)):
                rowsE.append({"setting": name, "metric": kind, "hardware": hwlab, **oneway([Y[i, :, hh] for i in range(nM)])})
    D, E = pd.DataFrame(rowsD), pd.DataFrame(rowsE)
    E["seed_range_gt_method_range"] = E.seed_range_mean > E.between_method_range
    df = pd.concat([A.assign(part="A. từng cặp cùng seed"), B.assign(part="B. theo cấu hình"), C.assign(part="C. theo task"),
                    D.assign(part="D. phân rã phương pháp × seed × máy"), E.assign(part="E. phương pháp vs seed riêng từng máy")], ignore_index=True)
    notes = ["21 cấu hình huấn luyện: PhoBERT-v2 CE/weighted_ce/focal/CB/oversample × đa nhiệm, đơn nhiệm sentiment, đơn nhiệm topic (15); XLM-R và ViSoBERT-spm đa nhiệm CE/focal/CB (6)."
             " Seed 42-44: run gốc RTX 4060 (code_hash 7144ac7f2f / fb33b008bb / bd3b44b357) vs run __hw3090 RTX 3090 (1d71ffefb5 Q4 / 7592079afa Q5), cùng config_hash; logit_adjust (run ảo) không tính.",
             "Δ = 3090 − 4060 (điểm %), cùng cấu hình và cùng seed. sd_seed: SD (ddof = 1) giữa 3 seed trong cùng máy. abs_delta_over_sd_seed: |Δ| TB / SD seed TB hai máy.",
             "C: Wilcoxon một mẫu (hai phía) trên Δ TB 3 seed của từng (cấu hình, task) — kiểm tra có lệch hệ thống theo máy hay không; mô tả, p không hiệu chỉnh, ngoài họ Holm.",
             "D: ANOVA 3 yếu tố không lặp, mô hình cộng như T17b (σ²_X = max(0, (MS_X − MS_dư)/số run mỗi mức X), tương tác gộp vào phần dư). E: như T13 (3 seed) riêng từng máy."]
    R.write(df, out, "T17c_hw_full", "T17c. Đủ 21 cấu hình × 3 seed: RTX 4060 (run gốc) vs RTX 3090 (__hw3090)", notes=notes)
    dcols = ["setting", "metric", "n_methods"] + [c for c in D.columns if c.startswith(("share_pct", "p_F"))] + ["eta2_pct[hardware]", "eta2_pct[seed×hardware]"]
    R._md_parts(out, "T17c_hw_full",
                [("C. Theo task (Δ = 3090 − 4060)", C, list(C.columns)),
                 ("B. Theo cấu hình", B, ["model", "setting", "method", "task", "delta_macro_mean", "abs_delta_macro_mean", "sd_seed_macro_4060", "sd_seed_macro_3090", "abs_delta_over_sd_seed_macro",
                                          "delta_minF1_mean", "abs_delta_minF1_mean", "abs_delta_over_sd_seed_minF1", "pct_test_pred_differ_mean", "best_epoch_same"]),
                 ("D. Phân rã phương pháp × seed × máy (thành phần phương sai, %)", D, dcols),
                 ("E. Phương pháp vs seed riêng từng máy (s42-44)", E, ["setting", "metric", "hardware", "n_methods", "between_method_range", "seed_range_mean", "seed_range_gt_method_range",
                                                                         "ratio_var_method_over_seed", "anova_p"]),
                 ("A. Từng cặp cùng seed", A, ["model", "setting", "method", "task", "seed", "best_epoch_4060", "best_epoch_3090", "macro_4060", "macro_3090", "delta_macro",
                                               "minF1_4060", "minF1_3090", "delta_minF1", "pct_test_pred_differ"])],
                "T17c. Đủ 21 cấu hình × 3 seed: RTX 4060 (run gốc) vs RTX 3090 (__hw3090)")
    print(C.round(3).to_string(index=False))
    return df


TABLES = ["T15b", "T16b", "T17b", "T17c"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--out_dir", default="paper_assets/revision")
    ap.add_argument("--only", nargs="*", default=None, choices=TABLES)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--n_hier", type=int, default=10000)
    ap.add_argument("--hardware", choices=R.HWS.HARDWARE, default="3090")
    a = ap.parse_args()
    if a.hardware != "3090":
        sys.exit("Bảng của script 18 định nghĩa trên RTX 3090 (T15b, T16b) hoặc so 2 máy (T17b, T17c); bản lẫn máy tương ứng: T15/T16/T17 của script 14 (--hardware mixed).")
    global HWCTX
    root = project_root(); out = root / a.out_dir
    ctx = R.Ctx(root, a.runs_dir, "mixed")  # suffix "" = run gốc không hậu tố (để đối chiếu 4060); nhóm 3090 lấy qua g3090
    HWCTX = R.Ctx(root, a.runs_dir, "3090")
    rp = {"macro": np.random.default_rng(54335), "minority": np.random.default_rng(54336)}
    rh = {"macro": np.random.default_rng(20261205), "minority": np.random.default_rng(20261206)}
    for t in a.only or TABLES:
        print(f"===== {t} =====")
        {"T15b": lambda: t15b(ctx, out, a.n_perm, a.n_hier, rp, rh), "T16b": lambda: t16b(ctx, out), "T17b": lambda: t17b(ctx, out), "T17c": lambda: t17c(ctx, out)}[t]()


if __name__ == "__main__":
    main()
