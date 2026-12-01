"""R4 hình cho bản sửa (ghi paper_assets/revision/figures/, KHÔNG đụng F1-F10 cũ).

F11_relabel      thay Hình 2: đợt 1 (mô tả lại từ relabel1_analysis.csv) + đợt 2 (relabel2_analysis.csv; chưa có -> ô 'chờ phiếu').
F12_scarcity     learning curve (trục số lượng lớp thiểu số) và trục tỉ lệ (R1 g), từ T16b_scarcity_3090.csv (mốc đầy đủ = ST CE __hw3090,
                 cùng RTX 3090 với các tập con; trước 2026-11-29 15:03 dùng mốc 4060 của T16) + run trên đĩa (điểm từng seed).

Cách chạy: python scripts/15_revision_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import project_root

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out / name}.png/.pdf")


def f11(root, rev, out):
    r1 = pd.read_csv(rev / "relabel1_analysis.csv", encoding="utf-8-sig").set_index("metric")["value"]
    v = lambda k: float(r1[k])
    groups = [("Neutral – mô hình sai", v("neutral_err_keep"), v("neutral_err_consensus_diff"), v("neutral_err_disagree")),
              ("Other – mô hình sai", v("other_err_keep"), v("other_err_consensus_diff"), v("other_err_disagree")),
              ("Neutral – đối chứng", v("ctrl_neutral_keep"), v("ctrl_neutral_consensus_diff"), v("ctrl_neutral_n") - v("ctrl_neutral_keep") - v("ctrl_neutral_consensus_diff")),
              ("Other – đối chứng", v("ctrl_other_keep"), v("ctrl_other_consensus_diff"), v("ctrl_other_n") - v("ctrl_other_keep") - v("ctrl_other_consensus_diff"))]
    cats = [("Giữ nhãn gốc", BLUE), ("Đồng thuận khác nhãn gốc", ORANGE), ("Hai người bất đồng", GRAY)]
    has2 = (rev / "relabel2_analysis.csv").exists()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for i, (lab, *vals) in enumerate(groups):
        n = sum(vals); left = 0.0
        for (cname, col), x in zip(cats, vals):
            w = 100 * x / n
            if w > 0:
                ax.barh(i, w, left=left, color=col, height=0.6, edgecolor="white", linewidth=2)
                if w >= 7:
                    ax.text(left + w / 2, i, f"{int(x)}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            left += w
        ax.text(101, i, f"n = {int(n)}", va="center", color=TEXT2, fontsize=8)
    ax.set_yticks(range(len(groups))); ax.set_yticklabels([g[0] for g in groups]); ax.invert_yaxis()
    ax.set_xlim(0, 112); ax.set_xlabel("% số dòng phiếu (số trong thanh = số dòng)")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title(f"Đợt 1 (phiếu chính thức): câu mô hình sai + đối chứng (122 dòng / 116 câu)\nκ sentiment {v('kappa_sentiment_rows'):.3f}, κ topic {v('kappa_topic_rows'):.3f}",
                 fontsize=9, loc="left", color=TEXT)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in cats], labels=[c for c, _ in cats],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=8)
    ax2 = axes[1]
    if not has2:
        ax2.set_axis_off()
        ax2.text(0.5, 0.5, "Đợt 2: mẫu ngẫu nhiên phân tầng (190 dòng)\n\nchờ phiếu", ha="center", va="center", fontsize=10, color=TEXT2,
                 transform=ax2.transAxes, bbox=dict(boxstyle="round,pad=0.8", fc="#f5f5f5", ec=GRID))
    else:
        # 08c --round 2: scope 'ước lượng có trọng số tầng cho test', metric '<task>: <loại> (%)', value/ci95_* đã ở %
        r2 = pd.read_csv(rev / "relabel2_analysis.csv", encoding="utf-8-sig")
        d = r2[r2.scope == "ước lượng có trọng số tầng cho test"].set_index("metric")
        col = {"giữ nhãn gốc": BLUE, "đồng thuận khác nhãn gốc": ORANGE, "bất đồng": GRAY}
        for i, task in enumerate(("sentiment", "topic")):
            left = 0.0
            for cname, c in col.items():
                w = float(d.loc[f"{task}: {cname} (%)", "value"])
                ax2.barh(i, w, left=left, color=c, height=0.6, edgecolor="white", linewidth=2)
                if w >= 12:
                    ax2.text(left + w / 2, i, f"{w:.1f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
                left += w
            q = d.loc[f"{task}: đồng thuận khác nhãn gốc (%)"]
            ax2.text(101, i, f"khác gốc {q.value:.1f}%\n[{q.ci95_lo:.1f}; {q.ci95_hi:.1f}]", va="center", fontsize=7.5, color=TEXT2)
        k = r2[r2.scope == "ngẫu nhiên (180)"].set_index("metric")["value"]
        ax2.set_yticks([0, 1]); ax2.set_yticklabels(["Sentiment", "Topic"]); ax2.invert_yaxis()
        ax2.set_xlim(0, 135); ax2.set_xlabel("% câu test, trọng số tầng (CI 95% bootstrap phân tầng)")
        ax2.xaxis.grid(True, color=GRID); ax2.set_axisbelow(True)
        ax2.set_title(f"Đợt 2: mẫu ngẫu nhiên phân tầng (180 + 10 lặp)\nκ sentiment {k['kappa_sentiment']:.3f}, κ topic {k['kappa_topic']:.3f}",
                      fontsize=9, loc="left", color=TEXT)
    save(fig, out, "F11_relabel")


FULL = "đầy đủ 3090 (s42-44)"  # mốc T16b: ST CE __hw3090 (Q4), cùng RTX 3090 với mọi tập con


def f12(root, rev, out):
    t = pd.read_csv(rev / "T16b_scarcity_3090.csv", encoding="utf-8-sig")
    runs = root / "runs"
    import json

    def seed_vals(task, suf):
        vals = []
        for s in (42, 43, 44):
            name = f"{task}__phobert-v2__ce__s{s}" + (f"__{suf}" if suf else "")
            m = json.loads((runs / name / "metrics_test.json").read_text(encoding="utf-8"))[task]
            vals.append(100 * m["per_class_report"]["Trung lập" if task == "sentiment" else "Khác"]["f1-score"])
        return vals

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    spec = {"sentiment": ("Sentiment – F1 Neutral", BLUE, "o"), "topic": ("Topic – F1 Other", ORANGE, "s")}
    # trục số lượng
    ax = axes[0]
    for task, (lab, col, mk) in spec.items():
        pts = [("minfrac0.25", 25), ("minfrac0.5", 50), ("hw3090", 100)]
        rows = [t[(t.task == task) & (t.condition == c)].iloc[0] for c in ("số lượng 25%", "số lượng 50%", FULL)]
        x = [p[1] for p in pts]; y = [r.F1_min_mean for r in rows]; e = [r.F1_min_sd for r in rows]
        ax.errorbar(x, y, yerr=e, color=col, marker=mk, ms=7, lw=2, capsize=3, label=lab, mec="white", mew=1.5)
        for (suf, xx) in pts:
            sv = seed_vals(task, suf)
            ax.scatter([xx + (-2 if task == "sentiment" else 2)] * len(sv), sv, color=col, alpha=0.35, s=14, lw=0)
        ax.annotate(f"n={int(rows[0].n_minority_train)}", (25, y[0]), textcoords="offset points", xytext=(8, -12 if task == "topic" else 6), fontsize=7.5, color=TEXT2)
        ax.annotate(f"n={int(rows[2].n_minority_train)}", (100, y[2]), textcoords="offset points", xytext=(-38, 8 if task == "sentiment" else -14), fontsize=7.5, color=TEXT2)
    ax.set_xticks([25, 50, 100]); ax.set_xticklabels(["25%", "50%", "100%"])
    ax.set_xlabel("Số mẫu lớp thiểu số giữ lại trong train (các lớp khác giữ nguyên)")
    ax.set_ylabel("F1 lớp thiểu số trên test (%)"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Trục số lượng (khan hiếm tuyệt đối)", fontsize=9, loc="left", color=TEXT)
    # trục tỉ lệ
    ax = axes[1]
    for task, (lab, col, mk) in spec.items():
        conds = [("tỉ lệ 1:1", "us1to1"), ("tỉ lệ 3:1", "us3to1"), (FULL, "hw3090")]
        rows = [t[(t.task == task) & (t.condition == c)].iloc[0] for c, _ in conds]
        x = [0, 1, 2]; y = [r.F1_min_mean for r in rows]; e = [r.F1_min_sd for r in rows]
        ax.errorbar(x, y, yerr=e, color=col, marker=mk, ms=7, lw=2, capsize=3, label=lab, mec="white", mew=1.5)
        for xx, (_, suf) in zip(x, conds):
            sv = seed_vals(task, suf)
            ax.scatter([xx + (-0.06 if task == "sentiment" else 0.06)] * len(sv), sv, color=col, alpha=0.35, s=14, lw=0)
        ax.annotate(lab, (2, y[2]), textcoords="offset points", xytext=(10, 9 if task == "sentiment" else -9), va="center", fontsize=8, color=TEXT)
    sr = t[(t.task == "sentiment") & (t.condition == FULL)].iloc[0].max_class_over_minority
    tr = t[(t.task == "topic") & (t.condition == FULL)].iloc[0].max_class_over_minority
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1:1", "3:1", f"gốc\n({sr:.1f}:1 / {tr:.1f}:1)"])
    ax.set_xlim(-0.3, 2.9)
    ax.set_xlabel("Tỉ lệ lớp lớn nhất : lớp thiểu số (giữ nguyên lớp thiểu số)")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Trục tỉ lệ (mất cân bằng)", fontsize=9, loc="left", color=TEXT)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, -0.14,"PhoBERT-v2 đơn nhiệm, CE, seed 42–44 (mean ± SD ddof = 1; chấm mờ = từng seed). Tập con train cố định (data_seed 2026), dev/test giữ nguyên.\n"
             "Mọi điểm cùng chạy trên RTX 3090: điểm '100% / gốc' là run đối chứng __hw3090 (Q4), cùng config với run gốc (số liệu: T16b).", fontsize=7.5, color=TEXT2)
    save(fig, out, "F12_scarcity")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev_dir", default="paper_assets/revision", help="thư mục chứa relabel*_analysis.csv, T16_scarcity.csv; hình ghi vào <rev_dir>/figures")
    ap.add_argument("--only", nargs="*", default=["F11", "F12"], choices=["F11", "F12"])
    a = ap.parse_args()
    root = project_root(); rev = root / a.rev_dir; out = rev / "figures"
    if "F11" in a.only:
        f11(root, rev, out)
    if "F12" in a.only:
        f12(root, rev, out)


if __name__ == "__main__":
    main()
