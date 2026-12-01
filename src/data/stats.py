"""Thống kê chi tiết cho báo cáo dữ liệu (readme_v1.md, Bước 1).

Mọi hàm ở đây chỉ ĐỌC dữ liệu đã có trong data/interim/*.parquet. Không hàm
nào "học" tham số từ dữ liệu (không có rò rỉ) — phù hợp mục 12.1.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.data.normalize import strong_normalize_series

# Số câu công bố chính thức của UIT-VSFC (readme_v1.md mục 1 và Bước 1).
OFFICIAL_COUNTS = {"train": 11426, "dev": 1583, "test": 3166}


def check_official_counts(n_sentences: dict[str, int]) -> list[str]:
    """So khớp số câu mỗi tập với số liệu công bố. Trả về danh sách lỗi (rỗng nếu khớp hết)."""
    errors = []
    for split, expected in OFFICIAL_COUNTS.items():
        actual = n_sentences.get(split)
        if actual != expected:
            errors.append(
                f"[{split}] số câu thực tế = {actual}, khác số liệu công bố UIT-VSFC = {expected}"
            )
    return errors


def label_distribution(df: pd.DataFrame, label_col: str, label_names: list[str]) -> dict[str, dict]:
    """Số lượng và % mỗi nhãn trong label_names (0.0% nếu nhãn không xuất hiện)."""
    counts = df[label_col].value_counts()
    total = len(df)
    out = {}
    for idx, name in enumerate(label_names):
        c = int(counts.get(idx, 0))
        out[name] = {"count": c, "pct": round(100.0 * c / total, 2) if total else 0.0}
    return out


def crosstab_sentiment_topic(
    df: pd.DataFrame, sentiment_names: list[str], topic_names: list[str]
) -> pd.DataFrame:
    """Bảng chéo cảm xúc x chủ đề (số lượng), ví dụ dùng trên tập train."""
    ct = pd.crosstab(df["sentiment_label"], df["topic_label"])
    ct = ct.reindex(index=range(len(sentiment_names)), columns=range(len(topic_names)), fill_value=0)
    ct.index = pd.Index(sentiment_names, name="sentiment")
    ct.columns = pd.Index(topic_names, name="topic")
    return ct


def _summarize_lengths(lengths: pd.Series) -> dict[str, float]:
    return {
        "mean": float(lengths.mean()),
        "p50": float(lengths.median()),
        "p95": float(lengths.quantile(0.95)),
        "max": int(lengths.max()),
    }


def word_length_stats(df: pd.DataFrame, text_col: str = "seg_sentence") -> dict[str, float]:
    """Độ dài câu tính theo số từ (câu đã tách từ, nối bằng khoảng trắng)."""
    lengths = df[text_col].fillna("").str.split().apply(len)
    return _summarize_lengths(lengths)


def subword_length_stats(texts: list[str], tokenizer, max_length: int) -> dict[str, float]:
    """Độ dài câu tính theo subword của một tokenizer cụ thể (gồm token đặc biệt,
    giống hệt cách scripts/02_tokenize.py sẽ gọi tokenizer), kèm tỷ lệ bị cắt ở max_length."""
    encoded = tokenizer(list(texts), truncation=False, add_special_tokens=True)
    lengths = pd.Series([len(ids) for ids in encoded["input_ids"]])
    stats = _summarize_lengths(lengths)
    stats["pct_truncated_at_max_length"] = round(100.0 * float((lengths > max_length).mean()), 2)
    stats["max_length_used"] = max_length
    return stats


def duplicate_pairs(df_train: pd.DataFrame, df_other: pd.DataFrame, key_col: str) -> pd.DataFrame:
    """Mọi cặp (dòng train, dòng other) có cùng giá trị key_col."""
    left = df_train[[key_col, "sentiment_label", "topic_label"]].reset_index().rename(
        columns={"index": "idx_train"}
    )
    right = df_other[[key_col, "sentiment_label", "topic_label"]].reset_index().rename(
        columns={"index": "idx_other"}
    )
    return left.merge(right, on=key_col, suffixes=("_train", "_other"))


def duplicate_summary(df_train: pd.DataFrame, df_other: pd.DataFrame, level: str) -> dict[str, Any]:
    """level: 'exact' (cột 'sentence') hoặc 'strong_normalized' (cột 'strong_norm',
    phải được thêm sẵn vào cả hai DataFrame trước khi gọi)."""
    key_col = "sentence" if level == "exact" else "strong_norm"
    pairs = duplicate_pairs(df_train, df_other, key_col)
    mismatched = pairs[
        (pairs["sentiment_label_train"] != pairs["sentiment_label_other"])
        | (pairs["topic_label_train"] != pairs["topic_label_other"])
    ]
    other_idx = sorted(pairs["idx_other"].unique().tolist())
    return {
        "n_pairs": int(len(pairs)),
        "n_other_sentences_duplicated": int(len(other_idx)),
        "n_mismatched_label_pairs": int(len(mismatched)),
        "other_idx_duplicated": other_idx,
    }


def add_strong_norm_column(df: pd.DataFrame) -> pd.DataFrame:
    """Trả về bản sao của df có thêm cột 'strong_norm' (chỉ dùng nội bộ để so trùng)."""
    df = df.copy()
    df["strong_norm"] = strong_normalize_series(df["sentence"])
    return df
