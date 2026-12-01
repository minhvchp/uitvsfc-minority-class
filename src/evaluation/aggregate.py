"""Đọc và tổng hợp kết quả nhiều run, dùng chung bởi `06_posthoc_logit_adjust.py`,
`07_significance.py`, `make_tables.py`, `make_figures.py` (readme_v1.md mục 8).

Mặc định: bỏ qua thư mục bắt đầu bằng `_` (ví dụ `_debug`, `_data_stats`) và mọi
run chưa `STATUS=finished` (mục 8.2). Có thể truyền `runs_dir` khác (ví dụ
`runs/_debug`) để tự kiểm script trên dữ liệu debug.
"""
from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml


@dataclass
class RunInfo:
    run_name: str
    run_dir: Path
    arch: str
    model: str
    loss: str
    seed: int
    status: str
    config_hash: str | None = None
    code_hash: str | None = None
    suffix: str = ""  # hậu tố siêu tham số (vd. "lr1e-5", "g0.5", "us1to1__hw3090"); "" = run chính

    def _read_json(self, fname: str) -> dict | None:
        p = self.run_dir / fname
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def metrics_dev(self) -> dict | None:
        return self._read_json("metrics_dev.json")

    def metrics_test(self) -> dict | None:
        return self._read_json("metrics_test.json")

    def env(self) -> dict | None:
        return self._read_json("env.json")

    def config(self) -> dict | None:
        p = self.run_dir / "config.yaml"
        if not p.exists():
            return None
        try:
            return yaml.safe_load(p.read_text(encoding="utf-8"))
        except (yaml.YAMLError, OSError):
            return None

    def history(self) -> list[dict]:
        p = self.run_dir / "history.jsonl"
        if not p.exists():
            return []
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows

    def predictions(self, split: str) -> pd.DataFrame | None:
        p = self.run_dir / f"predictions_{split}.csv"
        return pd.read_csv(p) if p.exists() else None

    def tasks(self) -> list[str]:
        m = self.metrics_test() or self.metrics_dev() or {}
        return [t for t in ("sentiment", "topic") if t in m]


SUFFIX_RE = re.compile(r"^(lr\d+e-\d+|g\d+(\.\d+)?|b0\.\d+|us\d+to1|minfrac0\.\d+|hw[a-z0-9]+)$")


def parse_run_name_full(run_name: str) -> dict | None:
    """{arch}__{model}__{loss}__s{seed}[__hậu tố]* -> dict(arch, model, loss, seed, suffix).
    Hậu tố hợp lệ (REVISION_PLAN R2.2): lr<x>e-<y>, g<γ>, b<β>, us<r>to1, minfrac<f>, hw<tên máy>.
    Tên có hậu tố lạ -> None (không nhận nhầm)."""
    parts = run_name.split("__")
    if len(parts) < 4:
        return None
    arch, model, loss, seed_part = parts[:4]
    if not seed_part.startswith("s"):
        return None
    try:
        seed = int(seed_part[1:])
    except ValueError:
        return None
    extra = parts[4:]
    if any(not SUFFIX_RE.match(x) for x in extra):
        return None
    return {"arch": arch, "model": model, "loss": loss, "seed": seed, "suffix": "__".join(extra)}


def parse_run_name(run_name: str) -> tuple[str, str, str, int] | None:
    """{arch}__{model}__{loss}__s{seed} (đúng 4 phần, KHÔNG hậu tố) - giữ nguyên hành vi cũ.
    Cũng khớp với run baseline {task}__tfidf-{nb|lr|svm}__none__s0 vì cùng 4 phần.
    Dùng parse_run_name_full() để đọc cả run có hậu tố."""
    p = parse_run_name_full(run_name)
    if p is None or p["suffix"]:
        return None
    return p["arch"], p["model"], p["loss"], p["seed"]


def discover_runs(runs_dir: str | Path, include_unfinished: bool = False, include_suffixed: bool = False,
                  seeds: list[int] | None = None) -> list[RunInfo]:
    """Mặc định CHỈ trả run chính (không hậu tố) như trước bản sửa. include_suffixed=True để lấy
    cả run có hậu tố (lr/γ/β/undersampling/hw). seeds: chỉ giữ các seed này (vd. [42, 43, 44])."""
    runs_dir = Path(runs_dir)
    out: list[RunInfo] = []
    if not runs_dir.exists():
        return out
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        parsed = parse_run_name_full(d.name)
        if parsed is None or (parsed["suffix"] and not include_suffixed):
            continue
        arch, model, loss, seed = parsed["arch"], parsed["model"], parsed["loss"], parsed["seed"]
        if seeds is not None and seed not in seeds and not model.startswith("tfidf-"):
            continue
        status_path = d / "STATUS"
        status = status_path.read_text(encoding="utf-8").strip() if status_path.exists() else ""
        if status != "finished" and not include_unfinished:
            continue
        config_hash = code_hash = None
        cfg_path = d / "config.yaml"
        if cfg_path.exists():
            try:
                config_hash = yaml.safe_load(cfg_path.read_text(encoding="utf-8")).get("config_hash")
            except (yaml.YAMLError, OSError):
                pass
        env_path = d / "env.json"
        if env_path.exists():
            try:
                code_hash = json.loads(env_path.read_text(encoding="utf-8")).get("code_hash")
            except (json.JSONDecodeError, OSError):
                pass
        out.append(RunInfo(d.name, d, arch, model, loss, seed, status, config_hash, code_hash, parsed["suffix"]))
    return out


def is_baseline(run: RunInfo) -> bool:
    return run.model.startswith("tfidf-")


def mean_std(values: list[float]) -> tuple[float, float]:
    values = [v for v in values if v == v]  # bỏ NaN
    if not values:
        return float("nan"), float("nan")
    m = statistics.mean(values)
    s = statistics.pstdev(values) if len(values) > 1 else 0.0
    return m, s


def fmt_pct(mean: float, std: float, digits: int = 1) -> str:
    if mean != mean:
        return "—"
    return f"{mean * 100:.{digits}f} ± {std * 100:.{digits}f}"


def group_by(runs: list[RunInfo], keys: tuple[str, ...]) -> dict[tuple, list[RunInfo]]:
    groups: dict[tuple, list[RunInfo]] = {}
    for r in runs:
        key = tuple(getattr(r, k) for k in keys)
        groups.setdefault(key, []).append(r)
    return groups


def write_table(
    df: pd.DataFrame,
    out_csv: Path,
    out_md: Path,
    bold_cols: list[str] | None = None,
    higher_is_better: bool = True,
    caption: str = "",
) -> None:
    """Lưu .csv (xử lý tiếp) và .md (dán Word), in đậm giá trị tốt nhất mỗi cột
    trong bold_cols (mục 8.2). Nhận ô dạng "81.6 ± 0.4" hoặc số thường."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    md_df = df.copy()

    def extract(v):
        try:
            return float(str(v).split("±")[0].strip().rstrip("%"))
        except (ValueError, AttributeError):
            return None

    for col in bold_cols or []:
        if col not in md_df.columns:
            continue
        nums = md_df[col].map(extract)
        valid = nums.dropna()
        if valid.empty:
            continue
        best_idx = valid.idxmax() if higher_is_better else valid.idxmin()
        md_df.loc[best_idx, col] = f"**{md_df.loc[best_idx, col]}**"

    out_md.parent.mkdir(parents=True, exist_ok=True)
    header = f"# {caption}\n\n" if caption else ""
    try:
        body = md_df.to_markdown(index=False)
    except ImportError:
        body = md_df.to_csv(index=False, sep="|")
    out_md.write_text(header + body + "\n", encoding="utf-8")


def warn_incomplete_seeds(runs: list[RunInfo], expected_seeds: list[int]) -> list[str]:
    """Cảnh báo cấu hình (arch, model, loss) chưa đủ số seed mong đợi (mục 8.2)."""
    warnings = []
    groups = group_by(runs, ("arch", "model", "loss"))
    for (arch, model, loss), group in sorted(groups.items()):
        seeds = sorted({r.seed for r in group})
        missing = [s for s in expected_seeds if s not in seeds]
        if missing:
            warnings.append(f"{arch}__{model}__{loss}: thiếu seed {missing} (đã có {seeds})")
    return warnings
