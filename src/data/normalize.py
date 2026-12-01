"""Chuẩn hoá câu phản hồi: Unicode NFC, khoảng trắng, dấu câu lặp, chữ thường."""
from __future__ import annotations

import re
import unicodedata

_MULTI_SPACE = re.compile(r"\s+")
_MULTI_PUNCT = re.compile(r"([!?.,;:]){2,}")
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_sentence(text: str, lowercase: bool = True) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("​", "")
    if lowercase:
        text = text.lower()
    text = _MULTI_PUNCT.sub(r"\1", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text


def normalize_series(texts, lowercase: bool = True):
    return [normalize_sentence(t, lowercase=lowercase) for t in texts]


def strong_normalize(text: str) -> str:
    """Chuẩn hoá mạnh để phát hiện câu trùng gần giống nhau (Bước 1, mục 5):
    chữ thường, bỏ hết dấu câu/ký tự không phải chữ-số, gộp khoảng trắng.
    Chỉ dùng để SO SÁNH, không dùng làm đầu vào cho model."""
    text = normalize_sentence(text, lowercase=True)
    text = _NON_WORD.sub("", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text


def strong_normalize_series(texts):
    return [strong_normalize(t) for t in texts]
