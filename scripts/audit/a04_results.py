"""Mục 4 — Bảng 2 tính lại từ predictions_test.csv / predictions_dev.csv (PB6, PB14, PB23). CHỈ ĐỌC.

Mỗi run: nhãn số -> tên lớp qua config.yaml của run; tính accuracy, macro-F1, P/R/F1 từng lớp.
Gộp 3 seed: mean, SD ddof=1 và ddof=0; P/R/F1 "gộp dự đoán" (nối 3 seed) để so với "TB qua seed".
Đối chiếu từng run với metrics_{split}.json.

Đầu ra (audit/idx_only/): per_run_metrics.csv, full_results.csv (test), dev_results.csv,
        table2_check.csv, claims_a04.csv. Bản phát hành 2026-12-01: chỉ seed 42-44 (như lúc audit); không có câu văn.
"""
from __future__ import annotations

import numpy as np

from _common import (CLASSES, MINORITY, ROOT, TABLES, VI2EN, Claims, all_metrics, compare, f2, load_pred, main_runs,
                     mean, pd, read_json, save_csv, sd, tasks_of, worst)

C = Claims("a04")
runs = main_runs(include_old_visobert=True)

# ------------------------------------------------------------------ per-run
per = []
pooled_store = {}
max_json_diff = 0.0
for r in runs:
    for split in ("test", "dev"):
        mj = read_json(r["dir"] / f"metrics_{split}.json")
        for task in tasks_of(r["arch"]):
            idx, yt, yp = load_pred(r["dir"], split, task)
            m = all_metrics(yt, yp, task)
            # đối chiếu metrics json (tên lớp tiếng Việt)
            rep = mj[task]["per_class_report"]
            diffs = [abs(m["accuracy"] - mj[task]["accuracy"]), abs(m["macro_f1"] - mj[task]["f1_macro"])]
            for vi, en in VI2EN.items():
                if vi in rep:
                    diffs += [abs(m[f"F1_{en}"] - rep[vi]["f1-score"]), abs(m[f"P_{en}"] - rep[vi]["precision"]), abs(m[f"R_{en}"] - rep[vi]["recall"])]
            max_json_diff = max(max_json_diff, max(diffs))
            row = {"run_name": r["run_name"], "model": r["model"], "setting": r["arch"], "method": r["loss"], "seed": r["seed"],
                   "split": split, "task": task}
            row.update({k: (v * 100 if isinstance(v, float) else v) for k, v in m.items()})
            per.append(row)
            pooled_store.setdefault((r["model"], r["arch"], r["loss"], split, task), []).append((yt, yp))
per_df = pd.DataFrame(per)
save_csv(per_df.round(4), "per_run_metrics.csv")
print(f"  Lệch tối đa giữa predictions và metrics_*.json (acc, macro-F1, P/R/F1 lớp): {max_json_diff:.2e}")

# ------------------------------------------------------------------ aggregate
METRICS = ["accuracy", "macro_f1", "weighted_f1"]
agg = []
for (model, setting, method, split, task), g in per_df.groupby(["model", "setting", "method", "split", "task"]):
    row = {"model": model, "setting": setting, "method": method, "split": split, "task": task, "n_seeds": len(g),
           "seeds": ",".join(map(str, sorted(g.seed))),
           "note": "ViSoBERT cũ (tokenizer lỗi) — chỉ để đối chiếu" if model == "visobert" else ""}
    cols = METRICS + [f"{p}_{c}" for c in CLASSES[task] for p in ("P", "R", "F1")]
    for c in cols:
        v = g[c].tolist()
        row[f"{c}_mean"] = mean(v); row[f"{c}_sd1"] = sd(v, 1); row[f"{c}_sd0"] = sd(v, 0)
    yt = np.concatenate([a for a, _ in pooled_store[(model, setting, method, split, task)]])
    yp = np.concatenate([b for _, b in pooled_store[(model, setting, method, split, task)]])
    pm = all_metrics(yt, yp, task)
    for c in CLASSES[task]:
        for p in ("P", "R", "F1"):
            row[f"{p}_{c}_pooled"] = pm[f"{p}_{c}"] * 100
    agg.append(row)
agg_df = pd.DataFrame(agg)
order = {"phobert-v2": 0, "xlmr": 1, "visobert-spm": 2, "visobert": 3}
morder = {m: i for i, m in enumerate(["ce", "weighted_ce", "focal", "cb", "oversample", "logit_adjust"])}
agg_df = agg_df.sort_values(by=["split", "model", "setting", "task", "method"],
                            key=lambda s: s.map(order) if s.name == "model" else (s.map(morder) if s.name == "method" else s))
save_csv(agg_df[agg_df.split == "test"].round(4), "full_results.csv")
save_csv(agg_df[agg_df.split == "dev"].round(4), "dev_results.csv")


def get(model, setting, method, task, split="test"):
    q = agg_df[(agg_df.model == model) & (agg_df.setting == setting) & (agg_df.method == method) & (agg_df.task == task) & (agg_df.split == split)]
    return q.iloc[0] if len(q) else None


# ------------------------------------------------------------------ 4.1 / 4.2 Bảng 2
T2 = {
    ("phobert-v2", "4.1"): {
        "ce": ("83.0 ± 0.3", "57.7 ± 0.9", "80.5 ± 1.4", "55.0 ± 4.6"),
        "weighted_ce": ("82.5 ± 0.8", "56.3 ± 2.0", "80.4 ± 0.4", "55.7 ± 1.5"),
        "focal": ("82.4 ± 0.8", "55.8 ± 2.1", "80.4 ± 0.2", "56.7 ± 0.5"),
        "cb": ("83.4 ± 0.2", "59.1 ± 0.4", "80.6 ± 0.5", "56.8 ± 1.9"),
        "oversample": ("82.9 ± 0.7", "57.7 ± 2.3", "80.4 ± 0.2", "55.7 ± 0.4"),
        "logit_adjust": ("83.9 ± 0.4", "60.5 ± 1.0", "80.6 ± 1.3", "56.1 ± 3.9"),
    },
    ("xlmr", "4.2"): {
        "ce": ("80.8 ± 1.2", "52.4 ± 3.2", "80.2 ± 0.5", "55.1 ± 1.4"),
        "focal": ("81.2 ± 1.0", "53.7 ± 3.1", "78.4 ± 0.4", "52.3 ± 0.4"),
        "cb": ("83.0 ± 0.4", "58.9 ± 0.9", "80.2 ± 0.4", "57.3 ± 1.3"),
        "logit_adjust": ("81.2 ± 0.7", "53.8 ± 1.6", "79.7 ± 0.4", "54.9 ± 0.5"),
    },
}
COLS = [("sentiment", "macro_f1", "Sent. macro-F1"), ("sentiment", "F1_Neutral", "Neutral F1"),
        ("topic", "macro_f1", "Topic macro-F1"), ("topic", "F1_Other", "Other F1")]
chk = []
sd_votes = {"ddof0": 0, "ddof1": 0, "none": 0}
for (model, sec), methods in T2.items():
    for method, vals in methods.items():
        for (task, col, label), man in zip(COLS, vals):
            r = get(model, "multitask", method, task)
            mm, ms = man.split("±")
            st_mean = compare(mm.strip(), r[f"{col}_mean"])
            ok0 = compare(ms.strip(), r[f"{col}_sd0"]) == "OK"; ok1 = compare(ms.strip(), r[f"{col}_sd1"]) == "OK"
            sd_votes["ddof0" if ok0 else ("ddof1" if ok1 else "none")] += 1
            st = worst(st_mean, "OK" if (ok0 or ok1) else "MISMATCH")
            note = "SD khớp ddof=0" if ok0 else ("SD chỉ khớp ddof=1" if ok1 else "SD lệch cả ddof=0 và ddof=1")
            chk.append({"section": sec, "model": model, "method": method, "metric": label, "manuscript": man,
                        "mean": r[f"{col}_mean"], "sd_ddof0": r[f"{col}_sd0"], "sd_ddof1": r[f"{col}_sd1"], "status": st, "note": note})
            C.add(f"{sec}-{model}-{method}-{label.replace(' ', '')}", f"Bảng 2 {model} đa nhiệm {method}: {label}", man,
                  f"{f2(r[f'{col}_mean'])} ± {f2(r[f'{col}_sd0'])} (ddof=0) / ± {f2(r[f'{col}_sd1'])} (ddof=1)",
                  f"runs/multitask__{model}__{method}__s4*/predictions_test.csv", st, "PB14, PB23", note)
chk_df = pd.DataFrame(chk)
save_csv(chk_df.round(4), "table2_check.csv")
print("  SD bản thảo khớp:", sd_votes)

# ------------------------------------------------------------------ 4.3 bổ sung (chỉ báo đã có)
spm = [m for m in ("ce", "focal", "cb", "logit_adjust") if get("visobert-spm", "multitask", m, "sentiment") is not None]
st_methods = sorted(agg_df[(agg_df.model == "phobert-v2") & (agg_df.setting != "multitask") & (agg_df.split == "test")].method.unique())
C.add("4.3", "Bổ sung PB14/PB23/PB6: ViSoBERT-spm, PhoBERT đơn nhiệm, accuracy, P/R/F1 từng lớp, dev",
      "chưa có trong bản thảo", f"ViSoBERT-spm đa nhiệm: {spm}; PhoBERT đơn nhiệm (sentiment, topic): {st_methods}; đủ accuracy, P/R/F1 3+4 lớp, "
      "mean ± SD (ddof 0/1) và P/R/F1 gộp dự đoán, cho test và dev", "audit/full_results.csv; audit/dev_results.csv", "OK", "PB6, PB14, PB23")

# ------------------------------------------------------------------ 4.4 P/R
PR = {("ce", "Neutral"): ("72.3", "48.1"), ("cb", "Neutral"): ("65.4", "53.9"), ("logit_adjust", "Neutral"): ("69.6", "53.7"),
      ("ce", "Other"): ("66.8", "47.2"), ("cb", "Other"): ("56.2", "57.9"), ("logit_adjust", "Other"): ("60.8", "53.9")}
for (method, cls), (mp, mr) in PR.items():
    task = "sentiment" if cls == "Neutral" else "topic"
    r = get("phobert-v2", "multitask", method, task)
    s_mean = worst(compare(mp, r[f"P_{cls}_mean"]), compare(mr, r[f"R_{cls}_mean"]))
    s_pool = worst(compare(mp, r[f"P_{cls}_pooled"]), compare(mr, r[f"R_{cls}_pooled"]))
    C.add(f"4.4-{method}-{cls}", f"P/R lớp {cls}, PhoBERT đa nhiệm {method}", f"{mp}/{mr}",
          f"TB qua seed {f2(r[f'P_{cls}_mean'])}/{f2(r[f'R_{cls}_mean'])}; gộp dự đoán {f2(r[f'P_{cls}_pooled'])}/{f2(r[f'R_{cls}_pooled'])}",
          f"runs/multitask__phobert-v2__{method}__s4*/predictions_test.csv", s_mean, "PB23",
          f"Khớp kiểu 'TB qua seed': {s_mean}; kiểu 'gộp dự đoán': {s_pool}")

# ------------------------------------------------------------------ 4.5
test = per_df[per_df.split == "test"]
neu = test[test.task == "sentiment"].copy()
neu_cur = neu[neu.model != "visobert"]
mx_run = neu_cur.loc[neu_cur.F1_Neutral.idxmax()]
mx_mean_tab = agg_df[(agg_df.split == "test") & (agg_df.task == "sentiment") & (agg_df.model != "visobert")]
mx_mean = mx_mean_tab.loc[mx_mean_tab.F1_Neutral_mean.idxmax()]
n_over = int((neu_cur.F1_Neutral > 61).sum())
dev_neu = per_df[(per_df.split == "dev") & (per_df.task == "sentiment") & (per_df.model != "visobert")]
C.add("4.5a", "Neutral F1 không vượt 61% ở mọi mô hình/phương pháp (mean và từng run)", "≤ 61%",
      f"max mean = {f2(mx_mean.F1_Neutral_mean)} ({mx_mean.model}/{mx_mean.setting}/{mx_mean.method}); max từng run = {f2(mx_run.F1_Neutral)} "
      f"({mx_run.run_name}); số run > 61: {n_over}/{len(neu_cur)} (test; đã gồm ViSoBERT-spm, đơn nhiệm; dev max = {f2(dev_neu.F1_Neutral.max())})",
      "audit/per_run_metrics.csv", "OK" if n_over == 0 else "MISMATCH", "PB23",
      "Áp cho TEST; ViSoBERT cũ (tokenizer lỗi) loại khỏi phạm vi")

# Δ F1 lớp thiểu số so với CE (theo mean)
rows = []
cur = agg_df[(agg_df.split == "test") & (agg_df.model != "visobert")]
for (model, setting, task), g in cur.groupby(["model", "setting", "task"]):
    ce = g[g.method == "ce"]
    if ce.empty:
        continue
    base = ce.iloc[0][f"F1_{MINORITY[task]}_mean"]
    for _, r in g[g.method != "ce"].iterrows():
        rows.append({"model": model, "setting": setting, "task": task, "method": r.method, "minority": MINORITY[task],
                     "delta_minority_f1": r[f"F1_{MINORITY[task]}_mean"] - base,
                     "delta_macro_f1": r["macro_f1_mean"] - ce.iloc[0]["macro_f1_mean"]})
dm = pd.DataFrame(rows)
save_csv(dm.round(4), "minority_delta_vs_ce.csv")
best = dm.loc[dm.groupby(["model", "setting", "task"]).delta_minority_f1.idxmax()]
pos = dm[dm.delta_minority_f1 > 0]
ph_mt = best[(best.model == "phobert-v2") & (best.setting == "multitask")]
C.add("4.5b", "Lớp thiểu số chỉ tăng 1–3 điểm F1", "1–3 điểm",
      "Mức tăng tốt nhất so với CE: " + "; ".join(f"{r.model}/{r.setting}/{r.minority}: {r.delta_minority_f1:+.2f} ({r.method})" for r in best.itertuples())
      + f". Mọi Δ dương nằm trong [{pos.delta_minority_f1.min():.2f}, {pos.delta_minority_f1.max():.2f}]",
      "audit/minority_delta_vs_ce.csv",
      "OK" if best.delta_minority_f1.between(0.95, 3.05).all() else "MISMATCH", "PB23",
      f"Đúng cho PhoBERT-v2 đa nhiệm ({', '.join(f'{r.minority} {r.delta_minority_f1:+.2f}' for r in ph_mt.itertuples())}); "
      "không đúng nếu áp cho mọi mô hình/setting")

rng_rows = []
for (setting, task), g in cur[cur.model == "phobert-v2"].groupby(["setting", "task"]):
    for inc in (False, True):
        gg = g if inc else g[g.method != "logit_adjust"]
        rng_rows.append({"setting": setting, "task": task, "with_logit": inc, "n_methods": len(gg),
                         "range_macro_f1": gg.macro_f1_mean.max() - gg.macro_f1_mean.min(),
                         "best": gg.loc[gg.macro_f1_mean.idxmax(), "method"], "worst": gg.loc[gg.macro_f1_mean.idxmin(), "method"]})
rng = pd.DataFrame(rng_rows)
print(rng.round(3).to_string(index=False))
mt = rng[rng.setting == "multitask"]
C.add("4.5c", "PhoBERT: chênh macro-F1 giữa phương pháp ≤ 1.5 điểm cho cả 2 task", "≤ 1.5",
      "; ".join(f"{r.setting}/{r.task}{' (có logit)' if r.with_logit else ' (5 pp)'}: {r.range_macro_f1:.2f}" for r in rng.itertuples()),
      "audit/full_results.csv", "OK" if (rng.range_macro_f1.apply(lambda x: compare("1.5", min(x, 1.5)) == "OK" and round(x, 1) <= 1.5)).all() else "MISMATCH", "PB26",
      "Câu không giới hạn setting nên xét mọi setting PhoBERT: đơn nhiệm topic = 2.23 > 1.5 → MISMATCH. "
      "Nếu chỉ xét đa nhiệm: 1.05 (5 pp) / 1.52 (6 pp, làm tròn 1.5) và 0.23/0.25 → đúng ở mức 1 chữ số thập phân")
xs = get("xlmr", "multitask", "ce", "sentiment"); xc = get("xlmr", "multitask", "cb", "sentiment")
C.add("4.5d", "XLM-R SD sentiment macro-F1: 1.2 (CE) → 0.4 (CB)", "1.2 → 0.4",
      f"{f2(xs.macro_f1_sd0)} → {f2(xc.macro_f1_sd0)} (ddof=0); {f2(xs.macro_f1_sd1)} → {f2(xc.macro_f1_sd1)} (ddof=1)",
      "runs/multitask__xlmr__{ce,cb}__s4*/predictions_test.csv",
      worst(compare("1.2", xs.macro_f1_sd0), compare("0.4", xc.macro_f1_sd0)), "PB23", "Bản thảo dùng ddof=0")

# ------------------------------------------------------------------ 4.6 accuracy
acc_rows = []
for task in ("sentiment", "topic"):
    t = test[(test.task == task) & (test.model != "visobert")]
    a = cur[cur.task == task]
    acc_rows.append(f"{task}: max từng run {f2(t.accuracy.max())} ({t.loc[t.accuracy.idxmax(), 'run_name']}), "
                    f"max mean cấu hình {f2(a.accuracy_mean.max())}, TB mọi run {f2(t.accuracy.mean())}, min {f2(t.accuracy.min())}")
tt = test[(test.task == "topic") & (test.model != "visobert")]
ts = test[(test.task == "sentiment") & (test.model != "visobert")]
C.add("4.6a", "'>90% accuracy' (mở đầu) — sentiment", "> 90%", acc_rows[0] + f"; số run > 90: {int((ts.accuracy > 90).sum())}/{len(ts)}",
      "audit/per_run_metrics.csv", "OK" if (ts.accuracy > 90).all() else "MISMATCH", "PB6")
C.add("4.6b", "'>90% accuracy' (mở đầu) — topic", "> 90%", acc_rows[1] + f"; số run > 90: {int((tt.accuracy > 90).sum())}/{len(tt)}",
      "audit/per_run_metrics.csv", "OK" if cur[cur.task == "topic"].accuracy_mean.max() > 90 else "MISMATCH", "PB6",
      f"Không cấu hình nào có accuracy topic trung bình > 90%; chỉ {int((tt.accuracy > 90).sum())} run lẻ vượt 90 "
      f"({', '.join(tt[tt.accuracy > 90].run_name)})")

C.add("4.0", "metrics_*.json khớp predictions_*.csv (mọi run, test+dev)", "—", f"lệch tối đa {max_json_diff:.1e}",
      "runs/*/metrics_*.json; runs/*/predictions_*.csv", "OK" if max_json_diff < 1e-6 else "MISMATCH", "", "")

# đối chiếu với paper_assets/tables (T3/T4/T4b/T5) — ddof=0
def parse_pm(s):
    a, b = str(s).replace("*", "").split("±")
    return float(a), float(b)
n_cmp = n_bad = 0; bad = []
t5 = pd.read_csv(TABLES / "T5_phase2.csv", encoding="utf-8-sig")
MD = {"PhoBERT-v2": "phobert-v2", "ViSoBERT": "visobert-spm", "XLM-R": "xlmr"}
for _, r in t5.iterrows():
    q = get(MD[r.model], "multitask", r.method, r.task)
    for col, mine in (("f1_macro", "macro_f1"), ("accuracy", "accuracy"), ("f1_weighted", "weighted_f1")):
        m, s = parse_pm(r[col]); n_cmp += 1
        if compare(f"{m:.1f}", q[f"{mine}_mean"]) != "OK" or compare(f"{s:.1f}", q[f"{mine}_sd0"]) != "OK":
            n_bad += 1; bad.append(f"T5 {r.model}/{r.method}/{r.task}/{col}")
t4b = pd.read_csv(TABLES / "T4b_per_class_f1_models.csv", encoding="utf-8-sig")
for _, r in t4b.iterrows():
    q = get(MD[r.model], "multitask", r.method, r.task)
    for vi, en in VI2EN.items():
        col = f"f1_{vi}"
        if col in r and isinstance(r[col], str) and "±" in r[col]:
            m, s = parse_pm(r[col]); n_cmp += 1
            if compare(f"{m:.1f}", q[f"F1_{en}_mean"]) != "OK" or compare(f"{s:.1f}", q[f"F1_{en}_sd0"]) != "OK":
                n_bad += 1; bad.append(f"T4b {r.model}/{r.method}/{en}")
t3 = pd.read_csv(TABLES / "T3_main_results.csv", encoding="utf-8-sig")
t4 = pd.read_csv(TABLES / "T4_per_class_f1.csv", encoding="utf-8-sig")
for tab, cols in ((t3, [("f1_macro", "macro_f1"), ("accuracy", "accuracy")]), (t4, [(f"f1_{vi}", f"F1_{en}") for vi, en in VI2EN.items()])):
    for _, r in tab[tab.setting.isin(["đa nhiệm", "đơn nhiệm"])].iterrows():
        arch = "multitask" if r.setting == "đa nhiệm" else r.task
        q = get("phobert-v2", arch, r.method.split(" ")[0], r.task)
        for col, mine in cols:
            if isinstance(r.get(col), str) and "±" in r[col]:
                m, s = parse_pm(r[col]); n_cmp += 1
                if compare(f"{m:.1f}", q[f"{mine}_mean"]) != "OK" or compare(f"{s:.1f}", q[f"{mine}_sd0"]) != "OK":
                    n_bad += 1; bad.append(f"T3/T4 {arch}/{r.method}/{r.task}/{col}")
C.add("4.7", "paper_assets/tables T3/T4/T4b/T5 khớp tính lại từ predictions (SD ddof=0)", "—",
      f"{n_cmp - n_bad}/{n_cmp} ô khớp" + (f"; lệch: {bad[:10]}" if bad else ""),
      "paper_assets/tables/T3,T4,T4b,T5 *.csv", "OK" if n_bad == 0 else "MISMATCH", "",
      "src/evaluation/aggregate.py::mean_std dùng statistics.pstdev → ddof=0")
C.save()
