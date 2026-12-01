"""Hình 2 của bài (bản sửa): kết quả gán nhãn lại, 8 thanh, nhãn tiếng Anh. Đọc relabel/round1_labels.csv, round2_labels.csv
(người gán A/B, chỉ idx + nhãn; xem relabel/README.md). Phân tích chính A + B; người gán C không dùng ở hình này.

Mỗi thanh: số câu mà hai người gán (A, B)
  - xác nhận nhãn gốc (A = B = nhãn gốc),
  - đồng thuận đổi nhãn (A = B ≠ nhãn gốc),
  - bất đồng (A ≠ B).
Đợt 1 (không ngẫu nhiên): câu mô hình đoán sai + câu đối chứng, theo nhóm Neutral / Other.
Đợt 2 (180 câu ngẫu nhiên phân tầng): theo nhãn gốc; số đếm KHÔNG trọng số (ước lượng có trọng số tầng: T20, T20e).
Số đếm được đối chiếu với EXPECTED (giá trị giảng viên cung cấp 2026-12-01); lệch thì in MISMATCH, exit 3, không vẽ.

Đầu ra: <out_dir>/Fig2_relabel.png/.pdf và Fig2_relabel_counts.csv (mặc định paper_assets/revision/figures).
Cách chạy: python scripts/19_figure2_relabel.py [--relabel_dir relabel] [--out_dir paper_assets/revision/figures]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import project_root

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"  # như F11 (scripts/15_revision_figures.py)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CATS = [("confirmed", "Both annotators confirmed the original label", BLUE),
        ("changed", "Both annotators agreed on a different label", ORANGE),
        ("disagree", "Annotators disagreed", GRAY)]
# (round, nhãn thanh, file, bộ lọc, nhiệm vụ) — thứ tự từ trên xuống
BARS = [
    (1, "Neutral, model errors", lambda d: (d.group == "model_error") & (d["class"] == "Neutral"), "sentiment"),
    (1, "Other, model errors", lambda d: (d.group == "model_error") & (d["class"] == "Other"), "topic"),
    (1, "Neutral, controls", lambda d: (d.group == "control") & (d["class"] == "Neutral"), "sentiment"),
    (1, "Other, controls", lambda d: (d.group == "control") & (d["class"] == "Other"), "topic"),
    (2, "Neutral", lambda d: (d.group == "stratified_random") & (d.orig_sentiment == "Neutral"), "sentiment"),
    (2, "Other", lambda d: (d.group == "stratified_random") & (d.orig_topic == "Other"), "topic"),
    (2, "Negative + Positive", lambda d: (d.group == "stratified_random") & d.orig_sentiment.isin(["Negative", "Positive"]), "sentiment"),
    (2, "Lecturer + Training program + Facility", lambda d: (d.group == "stratified_random") & d.orig_topic.isin(["Lecturer", "Training program", "Facility"]), "topic"),
]
EXPECTED = {  # (confirmed, changed, disagree)
    (1, "Neutral, model errors"): (9, 22, 14), (1, "Other, model errors"): (6, 9, 22),
    (1, "Neutral, controls"): (18, 0, 2), (1, "Other, controls"): (15, 0, 5),
    (2, "Neutral"): (26, 12, 16), (2, "Other"): (16, 20, 15),
    (2, "Negative + Positive"): (89, 14, 23), (2, "Lecturer + Training program + Facility"): (93, 15, 21),
}


def counts(df: pd.DataFrame, task: str) -> dict:
    a, b, o = f"A_{task}", f"B_{task}", f"orig_{task}"
    d = df[df[a].notna() & df[b].notna() & (df[a] != "") & (df[b] != "")]  # chỉ dòng đủ nhãn của nhiệm vụ đó (như 08c)
    return {"confirmed": int(((d[a] == d[b]) & (d[a] == d[o])).sum()), "changed": int(((d[a] == d[b]) & (d[a] != d[o])).sum()),
            "disagree": int((d[a] != d[b]).sum()), "n": len(d), "n_rows_in_group": len(df)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relabel_dir", default="relabel")
    ap.add_argument("--out_dir", default="paper_assets/revision/figures")
    a = ap.parse_args()
    root = project_root(); rd = root / a.relabel_dir; out = root / a.out_dir
    data = {r: pd.read_csv(rd / f"round{r}_labels.csv", encoding="utf-8-sig", keep_default_na=False, na_values=[""]) for r in (1, 2)}
    rows, bad = [], 0
    for rnd, lab, filt, task in BARS:
        c = counts(data[rnd][filt(data[rnd])], task)
        exp = EXPECTED[(rnd, lab)]
        ok = (c["confirmed"], c["changed"], c["disagree"]) == exp
        bad += not ok
        rows.append({"round": rnd, "bar": lab, "task": task, **c, "expected": "/".join(map(str, exp)), "status": "OK" if ok else "MISMATCH"})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if bad:
        print(f"{bad} thanh LỆCH giá trị đối chiếu - không vẽ, không tự chỉnh."); sys.exit(3)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "Fig2_relabel_counts.csv", index=False, encoding="utf-8-sig")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.6), gridspec_kw={"height_ratios": [4, 4], "hspace": 0.55})
    titles = {1: "Round 1: sentences the model got wrong, plus controls (not a random sample)",
              2: "Round 2: stratified random sample of the test set (180 sentences; unweighted counts)"}
    for ax, rnd in zip(axes, (1, 2)):
        sub = df[df["round"] == rnd].reset_index(drop=True)
        for i, r in sub.iterrows():
            left = 0.0
            for key, _, col in CATS:
                w = 100 * r[key] / r.n
                if w > 0:
                    ax.barh(i, w, left=left, color=col, height=0.62, edgecolor="white", linewidth=2)
                    if w >= 6:
                        ax.text(left + w / 2, i, str(int(r[key])), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
                left += w
            ax.text(101.5, i, f"n = {int(r.n)}", va="center", color=TEXT2, fontsize=8)
        ax.set_yticks(range(len(sub))); ax.set_yticklabels(sub.bar); ax.invert_yaxis()
        ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20)); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.set_title(titles[rnd], fontsize=9, loc="left", color=TEXT)
        ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("% of sentences in the group (numbers inside bars = sentence counts)")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in CATS], labels=[l for _, l, _ in CATS],
               loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=8)
    fig.text(0.01, -0.13, "Two annotators (A, B). Round 1 groups use the label the group is about (sentiment for Neutral, topic for Other); "
             "Round 2 bars group sentences by their original label.\nStratum-weighted estimates for the whole test set are in Tables S9 (T20, T20e).",
             fontsize=7.5, color=TEXT2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"Fig2_relabel.{ext}", dpi=200, bbox_inches="tight", metadata={"Creator": None, "Producer": None, "CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print(f"-> {out / 'Fig2_relabel'}.png/.pdf, Fig2_relabel_counts.csv (8/8 thanh khớp giá trị đối chiếu)")


if __name__ == "__main__":
    main()
