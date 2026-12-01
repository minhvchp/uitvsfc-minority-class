"""Tách từ tiếng Việt bằng VnCoreNLP (RDRSegmenter) cho đầu vào PhoBERT.

PhoBERT yêu cầu văn bản đã tách từ (ví dụ "sinh_viên", "giảng_viên").
Module này bọc py_vncorenlp, tự tải model nếu chưa có, và là singleton vì
JVM (qua py4j) chỉ khởi tạo được một lần trong một tiến trình Python.

Yêu cầu: đã cài Java (JDK 8+) và có trong PATH.
"""
from __future__ import annotations

import os
from pathlib import Path

from tqdm import tqdm

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

_segmenter = None


def get_segmenter(vncorenlp_dir: str | Path):
    global _segmenter
    if _segmenter is not None:
        return _segmenter

    import py_vncorenlp

    vncorenlp_dir = Path(vncorenlp_dir).resolve()
    vncorenlp_dir.mkdir(parents=True, exist_ok=True)

    jar_path = vncorenlp_dir / "VnCoreNLP-1.2.jar"
    if not jar_path.exists():
        logger.info("Chưa có model VnCoreNLP, đang tải về %s ...", vncorenlp_dir)
        py_vncorenlp.download_model(save_dir=str(vncorenlp_dir))

    # py_vncorenlp cần đổi working directory sang nơi chứa jar khi khởi tạo.
    cwd = os.getcwd()
    try:
        os.chdir(vncorenlp_dir)
        _segmenter = py_vncorenlp.VnCoreNLP(save_dir=str(vncorenlp_dir), annotators=["wseg"])
    finally:
        os.chdir(cwd)
    return _segmenter


def segment_sentence(segmenter, text: str) -> str:
    if not text:
        return text
    try:
        parts = segmenter.word_segment(text)
    except Exception:  # noqa: BLE001 - lỗi hiếm từ JVM với câu bất thường
        logger.warning("Lỗi tách từ, giữ nguyên câu gốc: %r", text[:80])
        return text
    return " ".join(parts) if parts else text


def segment_texts(texts, vncorenlp_dir: str | Path, show_progress: bool = True) -> list[str]:
    segmenter = get_segmenter(vncorenlp_dir)
    iterator = tqdm(texts, desc="Tách từ VnCoreNLP", disable=not show_progress)
    return [segment_sentence(segmenter, t) for t in iterator]
