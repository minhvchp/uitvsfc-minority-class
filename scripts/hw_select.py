"""Q5 (PROTOCOL_REVISION, Sai khác 2026-11-30 22:33): chọn tập run "chính" theo phần cứng. Dùng chung cho 07b, 08c, 12, 14, 18.

--hardware 3090 (mặc định): cấu hình chính (run không hậu tố) với seed 42-44 lấy run __hw3090 cùng (arch, model, loss, seed),
    seed 45-46 lấy run không hậu tố (vốn chạy trên RTX 3090). Mọi run được chọn (run ảo logit_adjust: theo run CE nguồn)
    phải chạy trên RTX 3090, nếu không thì dừng. TF-IDF (CPU, tất định) giữ nguyên. Cấu hình không có bản 3090 cho seed
    42-44 (ViSoBERT tokenizer lỗi) bị bỏ và được liệt kê trong `dropped`.
--hardware mixed: hành vi cũ = mọi run không hậu tố (s42-44 RTX 4060, s45-46 RTX 3090).
"""
from __future__ import annotations

import json
from pathlib import Path

HARDWARE = ("3090", "mixed")
HW_SUFFIX = "hw3090"
HW_SEEDS = {42, 43, 44}


def gpu_short(r) -> str:
    """'3090' / '4060' / 'CPU' / tên GPU gốc. Run ảo logit_adjust (không có env.json): GPU của run CE nguồn."""
    env = r.env() or {}
    g = env.get("gpu_name")
    if g is None and r.loss == "logit_adjust":
        src = (r.config() or {}).get("source_run")
        p = Path(r.run_dir).parent / str(src) / "env.json"
        if src and p.exists():
            g = json.loads(p.read_text(encoding="utf-8")).get("gpu_name")
    if r.model.startswith("tfidf"):
        return "CPU"
    return "3090" if g and "3090" in g else ("4060" if g and "4060" in g else str(g))


def select_main(all_runs, hardware: str = "3090", seeds=None):
    """all_runs: discover_runs(..., include_suffixed=True). Trả (runs_chính, dropped)."""
    assert hardware in HARDWARE, hardware
    main = [r for r in all_runs if r.suffix == "" and (seeds is None or r.seed in seeds)]
    if hardware == "mixed":
        return main, []
    hw = {(r.arch, r.model, r.loss, r.seed): r for r in all_runs if r.suffix == HW_SUFFIX}
    out, dropped = [], []
    for r in main:
        if r.model.startswith("tfidf"):
            out.append(r)
        elif r.seed in HW_SEEDS:
            h = hw.get((r.arch, r.model, r.loss, r.seed))
            (out.append(h) if h is not None else dropped.append(r.run_name))
        else:
            out.append(r)
    bad = [r.run_name for r in out if not r.model.startswith("tfidf") and gpu_short(r) != "3090"]
    if bad:
        raise SystemExit(f"--hardware 3090: run không chạy trên RTX 3090: {bad}")
    return out, dropped


def tag_suffix(hardware: str) -> str:
    """Hậu tố tên file đầu vào trung gian (T_sig_*, T13_variance_*): '' cho mixed (tên cũ), '_hw3090' cho 3090."""
    return "" if hardware == "mixed" else "_hw3090"
