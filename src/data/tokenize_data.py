"""Tokenize câu đã tách từ bằng tokenizer PhoBERT-v2 và lưu checkpoint tensor."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer


def load_sentencepiece_processor(pretrained_name: str):
    """Tải file SentencePiece GỐC (*.model) của `pretrained_name` trực tiếp qua
    huggingface_hub (KHÔNG qua lớp AutoTokenizer của transformers) và nạp bằng
    sentencepiece.SentencePieceProcessor. Dùng cho model có `tokenizer_backend:
    sentencepiece` trong config.models (xem docs/PROGRESS.md: transformers tự
    chuyển đổi sai tokenizer SentencePiece-BPE không có sẵn tokenizer.json)."""
    from huggingface_hub import hf_hub_download, list_repo_files
    import sentencepiece as spm

    files = list_repo_files(pretrained_name)
    model_files = [f for f in files if f.endswith(".model")]
    if not model_files:
        raise ValueError(f"Không tìm thấy file .model (SentencePiece) trong repo '{pretrained_name}'.")
    local_path = hf_hub_download(pretrained_name, model_files[0])
    return spm.SentencePieceProcessor(model_file=local_path)


def tokenize_dataframe(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    max_length: int,
    text_col: str = "seg_sentence",
) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        df[text_col].tolist(),
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "sentiment_label": torch.tensor(df["sentiment_label"].tolist(), dtype=torch.long),
        "topic_label": torch.tensor(df["topic_label"].tolist(), dtype=torch.long),
    }


def tokenize_dataframe_sentencepiece(
    df: pd.DataFrame,
    sp_processor,
    hf_tokenizer: AutoTokenizer,
    max_length: int,
    text_col: str = "norm_sentence",
) -> dict[str, torch.Tensor]:
    """Tokenize bằng SentencePieceProcessor GỐC thay vì AutoTokenizer.__call__:
    cắt câu thành mảnh (`sp_processor.encode(..., out_type=str)`), tra id từng
    mảnh bằng `hf_tokenizer.convert_tokens_to_ids` (KHÔNG tự suy luận +1 - xem
    kiểm tra (a) ở scripts/10_verify_visobert_spm.py), thêm <s>/</s>, cắt theo
    max_length, dựng attention_mask - trả về ĐÚNG định dạng tensor như
    `tokenize_dataframe` (để 04_train_model.py không cần đổi gì)."""
    bos_id = hf_tokenizer.bos_token_id
    eos_id = hf_tokenizer.eos_token_id
    pad_id = hf_tokenizer.pad_token_id
    content_budget = max_length - 2  # chỗ còn lại sau khi trừ <s> và </s>

    all_input_ids: list[list[int]] = []
    all_attention_mask: list[list[int]] = []
    for text in df[text_col].fillna("").tolist():
        pieces = sp_processor.encode(text, out_type=str)
        if len(pieces) > content_budget:
            pieces = pieces[:content_budget]
        piece_ids = hf_tokenizer.convert_tokens_to_ids(pieces) if pieces else []
        ids = [bos_id] + piece_ids + [eos_id]
        n_real = len(ids)
        pad_n = max_length - n_real
        if pad_n < 0:
            ids = ids[:max_length]
            pad_n = 0
        all_input_ids.append(ids + [pad_id] * pad_n)
        all_attention_mask.append([1] * len(ids) + [0] * pad_n)

    return {
        "input_ids": torch.tensor(all_input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(all_attention_mask, dtype=torch.long),
        "sentiment_label": torch.tensor(df["sentiment_label"].tolist(), dtype=torch.long),
        "topic_label": torch.tensor(df["topic_label"].tolist(), dtype=torch.long),
    }


def save_tokenized(tensors: dict[str, torch.Tensor], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, out_path)


def load_tokenized(path: str | Path) -> dict[str, torch.Tensor]:
    return torch.load(path, weights_only=True)


def processed_path(processed_dir: str | Path, model_name: str, split: str, max_length: int) -> Path:
    """Đường dẫn cache tokenize theo model (readme_v1.md Bước 2). phobert-v2 giữ
    đúng chỗ cũ (data/processed/<split>_maxlen<N>.pt) để không phá code cũ; các
    model khác dùng thư mục con data/processed/<model>/<split>_maxlen<N>.pt."""
    processed_dir = Path(processed_dir)
    base = processed_dir if model_name == "phobert-v2" else processed_dir / model_name
    return base / f"{split}_maxlen{max_length}.pt"


def subsample_tensors(tensors: dict[str, torch.Tensor], k: int, seed: int) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    """Lấy ngẫu nhiên (có seed) tối đa k dòng, giữ thứ tự tăng dần của chỉ số gốc.
    Dùng cho --debug (readme_v1.md Bước 3). Trả về tensor đã cắt + chỉ số đã chọn
    (để lấy đúng câu tương ứng trong DataFrame gốc khi cần, ví dụ xuất predictions)."""
    n = tensors["input_ids"].shape[0]
    k = min(k, n)
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(n, size=k, replace=False))
    subset = {key: val[idx] for key, val in tensors.items()}
    return subset, idx
