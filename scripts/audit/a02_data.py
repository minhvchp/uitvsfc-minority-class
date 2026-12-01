"""Mục 2 — Dữ liệu (Bảng 1, PB8). CHỈ ĐỌC.

Không có pyarrow cho trình thông dịch đang dùng nên KHÔNG đọc data/interim/*.parquet;
thay vào đó nạp lại train/dev/test bằng ĐÚNG hàm của project
(src.data.vsfc_loader.load_split trên data/raw/UIT-VSFC), rồi đối chiếu từng câu và nhãn
với predictions_dev/test.csv (vốn ghi từ cột `sentence` của parquet) để chứng minh trùng khớp.
Chuẩn hoá mạnh dùng đúng src.data.normalize.strong_normalize; đếm trùng dùng đúng
src.data.stats.duplicate_summary.

Đầu ra (audit/idx_only/, chỉ idx + nhãn, KHÔNG có câu văn):
    data_counts.csv, duplicates.csv, dup_test_train_detail.csv, dup_dev_test_detail.csv, dedup_results.csv, claims_a02.csv
Bản phát hành 2026-12-01: predictions_*.csv phát hành không có cột `sentence`, nên bước đối chiếu raw vs predictions
so câu khi có cột đó, còn không thì so idx và nhãn.
"""
from __future__ import annotations

import json

import numpy as np

from _common import (CLASSES, MINORITY, ROOT, RUNS, Claims, all_metrics, compare, f2, load_pred, main_runs, mean,
                     pd, save_csv, sd, tasks_of, worst)
from src.data.normalize import strong_normalize_series
from src.data.stats import add_strong_norm_column, duplicate_summary
from src.data.vsfc_loader import load_split

C = Claims("a02")
import yaml  # noqa: E402
raw = ROOT / yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))["paths"]["raw_dir"]
dfs = {s: load_split(raw, s) for s in ("train", "dev", "test")}

# --- đối chiếu với predictions (nguồn gốc parquet) -------------------------------
ref = RUNS / "multitask__phobert-v2__ce__s42"
for split in ("dev", "test"):
    p = pd.read_csv(ref / f"predictions_{split}.csv", encoding="utf-8-sig")
    same_sent = ((p["sentence"].astype(str).to_numpy() == dfs[split]["sentence"].astype(str).to_numpy()).all() if "sentence" in p.columns
                 else (p["idx"].to_numpy() == np.arange(len(dfs[split]))).all())  # bản phát hành: không có câu -> so idx
    same_lab = ((p["true_sentiment"].to_numpy() == dfs[split]["sentiment_label"].to_numpy()).all()
                and (p["true_topic"].to_numpy() == dfs[split]["topic_label"].to_numpy()).all())
    print(f"  {split}: raw vs predictions_{split}.csv -> câu trùng khớp={same_sent}, nhãn trùng khớp={same_lab}")
    assert same_sent and same_lab, "raw không khớp predictions -> dừng"

# --- 2.1-2.3 -----------------------------------------------------------------------
rows = []
for split, df in dfs.items():
    rows.append({"split": split, "item": "n_sentences", "count": len(df)})
    for task, col in (("sentiment", "sentiment_label"), ("topic", "topic_label")):
        vc = df[col].value_counts()
        for i, c in enumerate(CLASSES[task]):
            rows.append({"split": split, "item": f"{task}:{c}", "count": int(vc.get(i, 0))})
cnt = pd.DataFrame(rows)
save_csv(cnt, "data_counts.csv")
g = lambda s, it: int(cnt[(cnt.split == s) & (cnt.item == it)]["count"].iloc[0])
n = [g(s, "n_sentences") for s in ("train", "dev", "test")]
C.add("2.1", "Số câu train/dev/test", "11,426 / 1,583 / 3,166", " / ".join(f"{x:,}" for x in n),
      "data/raw/UIT-VSFC (load_split); predictions_*.csv", "OK" if n == [11426, 1583, 3166] else "MISMATCH", "PB8")
man_sent = {"Negative": (5325, 705, 1409), "Neutral": (458, 73, 167), "Positive": (5643, 805, 1590)}
man_topic = {"Lecturer": (8166, 1151, 2290), "Training program": (2201, 267, 572), "Facility": (497, 70, 145), "Other": (562, 95, 159)}
for code, task, man in (("2.2", "sentiment", man_sent), ("2.3", "topic", man_topic)):
    proj = {c: tuple(g(s, f"{task}:{c}") for s in ("train", "dev", "test")) for c in man}
    C.add(code, f"Phân bố nhãn {task} (train/dev/test mỗi lớp)", " · ".join(f"{c} {'/'.join(map(str, v))}" for c, v in man.items()),
          " · ".join(f"{c} {'/'.join(map(str, v))}" for c, v in proj.items()), "data/raw/UIT-VSFC; paper_assets/tables/T1_data_stats.csv",
          "OK" if proj == man else "MISMATCH", "PB8")

# --- 2.4, 2.5, 2.7 trùng lặp ---------------------------------------------------------
sn = {s: add_strong_norm_column(df) for s, df in dfs.items()}
dup_rows = []
details = {}
for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
    for level in ("exact", "strong_normalized"):
        sm = duplicate_summary(sn[a], sn[b], level)
        dup_rows.append({"pair": f"{a}_{b}", "level": level, "n_pairs": sm["n_pairs"],
                         "n_sentences_in_second_split": sm["n_other_sentences_duplicated"],
                         "n_pairs_label_mismatch(sent_or_topic)": sm["n_mismatched_label_pairs"]})
        details[(a, b, level)] = sm
dup = pd.DataFrame(dup_rows)
save_csv(dup, "duplicates.csv")
print(dup.to_string(index=False))

ov = json.loads((ROOT / "data" / "interim" / "test_overlap_ids.json").read_text(encoding="utf-8"))
test46 = details[("train", "test", "strong_normalized")]["other_idx_duplicated"]
dev27 = details[("train", "dev", "strong_normalized")]["other_idx_duplicated"]
C.add("2.4", "Số câu test trùng train sau chuẩn hoá mạnh", "46",
      f"{len(test46)} (khớp test_overlap_ids.json: {sorted(test46) == sorted(ov['union'])}; 49 cặp, exact=0)",
      "src/data/normalize.py::strong_normalize; data/interim/test_overlap_ids.json",
      "OK" if len(test46) == 46 and sorted(test46) == sorted(ov["union"]) else "MISMATCH", "PB8")
C.add("2.5", "Số câu dev trùng train", "27", f"{len(dev27)} (30 cặp, exact=0)", "src/data/stats.py::duplicate_summary",
      "OK" if len(dev27) == 27 else "MISMATCH", "PB8")

# chi tiết dev-test (2.7)
pairs = sn["dev"][["strong_norm", "sentence", "sentiment_label", "topic_label"]].reset_index().rename(columns={"index": "idx_dev"}).merge(
    sn["test"][["strong_norm", "sentence", "sentiment_label", "topic_label"]].reset_index().rename(columns={"index": "idx_test"}),
    on="strong_norm", suffixes=("_dev", "_test"))
pairs["exact_same"] = pairs["sentence_dev"] == pairs["sentence_test"]
pairs["same_sentiment"] = pairs["sentiment_label_dev"] == pairs["sentiment_label_test"]
pairs["same_topic"] = pairs["topic_label_dev"] == pairs["topic_label_test"]
pairs = pairs.drop(columns=["strong_norm", "sentence_dev", "sentence_test"])  # không phát hành câu văn
save_csv(pairs, "dup_dev_test_detail.csv")
ex = details[("dev", "test", "exact")]; st = details[("dev", "test", "strong_normalized")]
C.add("2.7", "Trùng dev–test (exact / chuẩn hoá mạnh)", "chưa có trong bản thảo (PB8)",
      f"exact: {ex['n_pairs']} cặp, {ex['n_other_sentences_duplicated']} câu test; mạnh: {st['n_pairs']} cặp, "
      f"{st['n_other_sentences_duplicated']} câu test, {pairs['idx_dev'].nunique()} câu dev; cùng nhãn sentiment {int(pairs.same_sentiment.sum())}/{len(pairs)}, "
      f"cùng topic {int(pairs.same_topic.sum())}/{len(pairs)}, khác ít nhất 1 nhãn {st['n_mismatched_label_pairs']}",
      "audit/dup_dev_test_detail.csv", "OK", "PB8", "Số liệu mới, không có giá trị bản thảo để so; trạng thái OK = tính được")

# 2.9 chi tiết 46 câu test trùng train
tp = sn["train"][["strong_norm", "sentence", "sentiment_label", "topic_label"]].reset_index().rename(columns={"index": "idx_train"}).merge(
    sn["test"][["strong_norm", "sentence", "sentiment_label", "topic_label"]].reset_index().rename(columns={"index": "idx_test"}),
    on="strong_norm", suffixes=("_train", "_test"))
tp["same_sentiment"] = tp.sentiment_label_train == tp.sentiment_label_test
tp["same_topic"] = tp.topic_label_train == tp.topic_label_test
save_csv(tp.drop(columns=["strong_norm", "sentence_train", "sentence_test"]), "dup_test_train_detail.csv")
per_test = tp.groupby("idx_test").agg(sent=("sentiment_label_test", "first"), topic=("topic_label_test", "first"),
                                      all_same_sent=("same_sentiment", "all"), all_same_topic=("same_topic", "all"),
                                      any_diff=("same_sentiment", lambda s: (~s).any()))
n_both_same = int((per_test.all_same_sent & per_test.all_same_topic).sum())
n_neu = int((per_test.sent == 1).sum()); n_oth = int((per_test.topic == 3).sum())
C.add("2.9", "46 câu test trùng train: nhãn có giống train không; số câu Neutral/Other", "chưa có trong bản thảo (PB8)",
      f"{n_both_same}/46 câu giống train cả 2 nhãn (49 cặp: {int(tp.same_sentiment.sum())} cùng sentiment, {int(tp.same_topic.sum())} cùng topic); "
      f"Neutral={n_neu}, Other={n_oth}", "audit/dup_test_train_detail.csv", "OK", "PB8")

# --- 2.8 kết quả trên test đã loại 46 câu ----------------------------------------------
excl = set(ov["union"])
runs = main_runs()
recs = []
for r in runs:
    for task in tasks_of(r["arch"]):
        pr = load_pred(r["dir"], "test", task)
        idx, yt, yp = pr
        mask = ~np.isin(idx, list(excl))
        full = all_metrics(yt, yp, task); ded = all_metrics(yt[mask], yp[mask], task)
        recs.append({"model": r["model"], "setting": r["arch"], "method": r["loss"], "seed": r["seed"], "task": task,
                     "macro_f1_full": full["macro_f1"] * 100, "macro_f1_dedup": ded["macro_f1"] * 100,
                     "minority_f1_full": full[f"F1_{MINORITY[task]}"] * 100, "minority_f1_dedup": ded[f"F1_{MINORITY[task]}"] * 100,
                     "acc_full": full["accuracy"] * 100, "acc_dedup": ded["accuracy"] * 100, "n_dedup": ded["n"]})
per_run = pd.DataFrame(recs)
save_csv(per_run, "dedup_per_run.csv")
out = []
for (model, setting, method, task), gdf in per_run.groupby(["model", "setting", "method", "task"]):
    row = {"model": model, "setting": setting, "method": method, "task": task, "n_seeds": len(gdf),
           "minority_class": MINORITY[task]}
    for m in ("macro_f1", "minority_f1", "acc"):
        for v in ("full", "dedup"):
            vals = gdf[f"{m}_{v}"].tolist()
            row[f"{m}_{v}_mean"] = mean(vals); row[f"{m}_{v}_sd1"] = sd(vals, 1); row[f"{m}_{v}_sd0"] = sd(vals, 0)
        row[f"delta_{m}_mean"] = row[f"{m}_dedup_mean"] - row[f"{m}_full_mean"]
        row[f"max_abs_delta_{m}_per_run"] = float((gdf[f"{m}_dedup"] - gdf[f"{m}_full"]).abs().max())
    out.append(row)
ded = pd.DataFrame(out)
for c in ded.columns:
    if ded[c].dtype == float:
        ded[c] = ded[c].round(4)
save_csv(ded, "dedup_results.csv")
mx = ded.delta_macro_f1_mean.abs().max(); mx_row = ded.loc[ded.delta_macro_f1_mean.abs().idxmax()]
mx_run = per_run.assign(d=(per_run.macro_f1_dedup - per_run.macro_f1_full).abs()).sort_values("d").iloc[-1]
mx_min = ded.delta_minority_f1_mean.abs().max()
print(f"  max |Δ macro-F1 (mean)| = {mx:.3f} tại {mx_row.model}/{mx_row.setting}/{mx_row.method}/{mx_row.task}; "
      f"max |Δ| theo run = {mx_run.d:.3f} ({mx_run.model}/{mx_run.setting}/{mx_run.method}/s{mx_run.seed}/{mx_run.task}); "
      f"max |Δ F1 lớp thiểu số| = {mx_min:.3f}")
C.add("2.6", "Bỏ câu trùng làm macro-F1 thay đổi ≤ 0.4 điểm", "≤ 0.4",
      f"max |Δ mean| = {mx:.2f} ({mx_row.model}/{mx_row.setting}/{mx_row.method}/{mx_row.task}); max |Δ| từng run = {mx_run.d:.2f}; "
      f"max |Δ F1 Neutral/Other mean| = {mx_min:.2f}", "audit/dedup_results.csv; audit/dedup_per_run.csv",
      "OK" if round(mx, 1) <= 0.4 else "MISMATCH", "PB8",
      "Áp cho mọi cấu hình chính (PhoBERT đa/đơn nhiệm, XLM-R, ViSoBERT-spm). F1 lớp thiểu số thay đổi lớn hơn macro-F1.")

# đối chiếu T9 (PhoBERT) — T9 dùng pstdev (ddof=0)
t9 = pd.read_csv(ROOT / "paper_assets" / "tables" / "T9_main_results_no_overlap.csv", encoding="utf-8-sig")
n_cmp = n_bad = 0
for _, r in t9[t9.setting.isin(["đa nhiệm", "đơn nhiệm"])].iterrows():
    arch = "multitask" if r.setting == "đa nhiệm" else r.task
    method = r.method.split(" ")[0]
    q = ded[(ded.model == "phobert-v2") & (ded.setting == arch) & (ded.method == method) & (ded.task == r.task)]
    m, s = [float(x) for x in r.f1_macro.replace("*", "").split("±")]
    n_cmp += 1
    if compare(f"{m:.1f}", q.macro_f1_dedup_mean.iloc[0]) != "OK" or compare(f"{s:.1f}", q.macro_f1_dedup_sd0.iloc[0]) != "OK":
        n_bad += 1
C.add("2.8a", "T9 (paper_assets) khớp tính lại từ predictions (đã loại 46 câu)", "T9_main_results_no_overlap.csv",
      f"{n_cmp - n_bad}/{n_cmp} dòng khớp (mean và SD ddof=0)", "paper_assets/tables/T9_main_results_no_overlap.csv; audit/dedup_results.csv",
      "OK" if n_bad == 0 else "MISMATCH", "PB8")
C.save()
