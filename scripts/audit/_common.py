"""Tiện ích dùng chung cho các script audit (CHỈ ĐỌC).

Bản phát hành (scripts/audit/, 2026-12-01; bản gốc ở audit/ giữ nguyên): mọi CSV đầu ra chỉ có idx và nhãn,
KHÔNG có câu văn UIT-VSFC. Đầu ra ghi vào audit/idx_only/ (script 14 đọc từ đó). Chỉ dùng seed 42-44 như lúc
audit (2026-11-28), để table2_check.csv đối chiếu đúng Bảng 2 của bản thảo. Đường dẫn có thể đổi qua biến môi trường:
AUDIT_OUT_DIR, AUDIT_TABLES_DIR (mặc định paper_assets/tables, bản phát hành: results/legacy_submitted/tables), AUDIT_RUNS_DIR.

- Không ghi gì ngoài thư mục đầu ra (mặc định audit/idx_only/).
- Luôn chạy bằng `python -B` (không sinh __pycache__ trong src/ hay scripts/);
  module này cũng tự đặt sys.dont_write_bytecode = True.
- Nhãn số trong predictions_*.csv được ánh xạ qua `labels` trong config.yaml của
  TỪNG run (không giả định thứ tự nhãn), rồi quy về tên chuẩn tiếng Anh.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
AUDIT = ROOT / os.environ.get("AUDIT_OUT_DIR", "audit/idx_only")
RUNS = ROOT / os.environ.get("AUDIT_RUNS_DIR", "runs")
_tables_default = "paper_assets/tables" if (ROOT / "paper_assets" / "tables").exists() else "results/legacy_submitted/tables"
TABLES = ROOT / os.environ.get("AUDIT_TABLES_DIR", _tables_default)
AUDIT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

# Tên nhãn trong config.yaml (tiếng Việt) -> tên chuẩn dùng trong audit.
VI2EN = {
    "Tiêu cực": "Negative", "Trung lập": "Neutral", "Tích cực": "Positive",
    "Giảng viên": "Lecturer", "Chương trình đào tạo - môn học": "Training program",
    "Cơ sở vật chất": "Facility", "Khác": "Other",
}
CLASSES = {
    "sentiment": ["Negative", "Neutral", "Positive"],
    "topic": ["Lecturer", "Training program", "Facility", "Other"],
}
MINORITY = {"sentiment": "Neutral", "topic": "Other"}
SEEDS = [42, 43, 44]


# --------------------------------------------------------------------------- #
# Run discovery
def parse_run_name(name: str):
    parts = name.split("__")
    if len(parts) not in (4, 5):
        return None
    arch, model, loss, seed_part = parts[:4]
    if not seed_part.startswith("s"):
        return None
    try:
        seed = int(seed_part[1:])
    except ValueError:
        return None
    extra = parts[4] if len(parts) == 5 else ""
    return {"arch": arch, "model": model, "loss": loss, "seed": seed, "extra": extra}


def all_run_dirs(runs_dir: Path | None = None) -> list[Path]:
    runs_dir = runs_dir or RUNS
    return sorted(d for d in runs_dir.iterdir() if d.is_dir() and not d.name.startswith("_"))


def read_text(p: Path) -> str | None:
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def read_json(p: Path):
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def read_yaml(p: Path):
    if not p.exists():
        return None
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def main_runs(include_old_visobert: bool = False, include_baseline: bool = False) -> list[dict]:
    """Run finished, tên 4 phần (không gồm run lr Giai đoạn 0)."""
    out = []
    for d in all_run_dirs():
        info = parse_run_name(d.name)
        if info is None or info["extra"]:
            continue
        if read_text(d / "STATUS") != "finished":
            continue
        if info["seed"] not in SEEDS:  # chỉ seed 42-44, như lúc audit (trước khi có s45-46)
            continue
        if info["model"].startswith("tfidf-") and not include_baseline:
            continue
        if info["model"] == "visobert" and not include_old_visobert:
            continue
        info["run_name"] = d.name
        info["dir"] = d
        out.append(info)
    return out


def tasks_of(arch: str) -> list[str]:
    return ["sentiment", "topic"] if arch == "multitask" else [arch]


# --------------------------------------------------------------------------- #
# Predictions with label mapping via config.yaml
def label_map(run_dir: Path, task: str) -> list[str]:
    cfg = read_yaml(run_dir / "config.yaml") or {}
    names = (cfg.get("labels") or {}).get(task)
    if not names:
        raise RuntimeError(f"{run_dir.name}: config.yaml không có labels.{task}")
    return [VI2EN[n] for n in names]


def load_pred(run_dir: Path, split: str, task: str):
    """-> (idx, y_true, y_pred) với nhãn đã quy về chỉ số CHUẨN theo CLASSES[task]."""
    p = run_dir / f"predictions_{split}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, encoding="utf-8-sig")
    names = label_map(run_dir, task)
    canon = CLASSES[task]
    remap = np.array([canon.index(n) for n in names])
    yt = remap[df[f"true_{task}"].to_numpy()]
    yp = remap[df[f"pred_{task}"].to_numpy()]
    return df["idx"].to_numpy(), yt, yp


# --------------------------------------------------------------------------- #
# Metrics (đúng công thức sklearn, zero_division=0)
def confusion(yt, yp, k):
    return np.bincount(np.asarray(yt) * k + np.asarray(yp), minlength=k * k).reshape(k, k)


def prf_from_cm(cm):
    tp = np.diag(cm).astype(float)
    pred_pos = cm.sum(axis=0).astype(float)
    true_pos = cm.sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(pred_pos > 0, tp / pred_pos, 0.0)
        r = np.where(true_pos > 0, tp / true_pos, 0.0)
        denom = 2 * tp + (pred_pos - tp) + (true_pos - tp)
        f = np.where(denom > 0, 2 * tp / denom, 0.0)
    return p, r, f


def macro_f1(yt, yp, k):
    """Giống f1_score(average='macro', labels=range(k), zero_division=0)."""
    _, _, f = prf_from_cm(confusion(yt, yp, k))
    return float(f.mean())


def all_metrics(yt, yp, task):
    k = len(CLASSES[task])
    cm = confusion(yt, yp, k)
    p, r, f = prf_from_cm(cm)
    present = (cm.sum(axis=1) + cm.sum(axis=0)) > 0  # sklearn không truyền labels -> chỉ lớp xuất hiện
    out = {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "macro_f1": float(f[present].mean()),
        "macro_p": float(p[present].mean()),
        "macro_r": float(r[present].mean()),
        "n": int(cm.sum()),
    }
    sup = cm.sum(axis=1)
    out["weighted_f1"] = float((f * sup).sum() / sup.sum())
    for i, c in enumerate(CLASSES[task]):
        out[f"P_{c}"] = float(p[i]); out[f"R_{c}"] = float(r[i]); out[f"F1_{c}"] = float(f[i])
        out[f"TP_{c}"] = int(cm[i, i]); out[f"predpos_{c}"] = int(cm[:, i].sum()); out[f"support_{c}"] = int(sup[i])
    return out


def sd(values, ddof):
    v = [x for x in values if x == x]
    if len(v) <= ddof:
        return float("nan")
    return float(np.std(v, ddof=ddof))


def mean(values):
    v = [x for x in values if x == x]
    return float(np.mean(v)) if v else float("nan")


# --------------------------------------------------------------------------- #
# So khớp với bản thảo
def round_half_up(x: float, digits: int) -> float:
    if x != x:
        return x
    q = Decimal(1).scaleb(-digits)
    return float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def decimals_of(s: str) -> int:
    s = str(s).strip().replace(",", "")
    return len(s.split(".")[1]) if "." in s else 0


def compare(manuscript: str | float, project: float, tol: float = 0.05) -> str:
    """OK nếu |round(project, d) - manuscript| <= tol, d = số chữ số thập phân của bản thảo."""
    if project is None or (isinstance(project, float) and math.isnan(project)):
        return "CANNOT VERIFY"
    m = float(str(manuscript).replace(",", ""))
    d = decimals_of(str(manuscript))
    return "OK" if abs(round_half_up(float(project), d) - m) <= tol + 1e-9 else "MISMATCH"


def worst(*statuses: str) -> str:
    order = {"OK": 0, "CANNOT VERIFY": 1, "MISMATCH": 2}
    return max(statuses, key=lambda s: order[s])


def f2(x) -> str:
    """Định dạng 2 chữ số thập phân (điểm %)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    return f"{x:.2f}"


# --------------------------------------------------------------------------- #
# Claims (mỗi script ghi audit/claims_aXX.csv; a11 gộp lại)
CLAIM_COLS = ["code", "claim", "manuscript_value", "project_value", "source_files", "status", "pb", "note"]


class Claims:
    def __init__(self, script_tag: str):
        self.path = AUDIT / f"claims_{script_tag}.csv"
        self.rows: list[dict] = []

    def add(self, code, claim, manuscript_value, project_value, source_files, status, pb="", note=""):
        assert status in ("OK", "MISMATCH", "CANNOT VERIFY"), status
        self.rows.append(dict(code=code, claim=claim, manuscript_value=manuscript_value,
                              project_value=project_value, source_files=source_files,
                              status=status, pb=pb, note=note))
        print(f"  [{status}] {code}: {claim} | bản thảo={manuscript_value} | project={project_value}")

    def save(self):
        with open(self.path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CLAIM_COLS)
            w.writeheader()
            w.writerows(self.rows)
        print(f"-> {self.path.relative_to(ROOT)} ({len(self.rows)} dòng)")


def save_csv(df: pd.DataFrame, name: str) -> Path:
    p = AUDIT / name
    text_cols = [c for c in df.columns if c in ("sentence", "câu", "strong_norm") or c.startswith(("sentence_", "câu_"))]
    assert not text_cols, f"{name}: còn cột câu văn {text_cols}"
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"-> {p.relative_to(ROOT)} ({len(df)} dòng)")
    return p
