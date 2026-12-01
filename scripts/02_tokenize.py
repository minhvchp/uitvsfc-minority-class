"""BƯỚC 2: Tokenize câu theo tokenizer của từng mô hình (`--model`).

Tham số `--model` (tên ngắn khai báo trong config/default.yaml, mục `models:`)
quyết định hai thứ:
    - Tokenizer dùng để mã hoá (HF ID tương ứng).
    - Dùng câu đã tách từ VnCoreNLP (`seg_sentence`) hay câu chuẩn hoá nhưng
      chưa tách từ (`norm_sentence`), theo cờ `use_segmentation` của model đó.
      PhoBERT bắt buộc tách từ; ViSoBERT và XLM-R dùng câu chưa tách từ.

Checkpoint:
    - `phobert-v2` (mặc định, giữ đúng hành vi code cũ): data/processed/<split>_maxlen<N>.pt
    - Các model khác: data/processed/<model>/<split>_maxlen<N>.pt

Cách chạy:
    python scripts/02_tokenize.py                       # phobert-v2, giống code cũ
    python scripts/02_tokenize.py --model visobert
    python scripts/02_tokenize.py --model xlmr --force
    python scripts/02_tokenize.py --max_length 128 --force
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from transformers import AutoTokenizer

from src.config import load_config, project_root, resolve_model
from src.data.stats import subword_length_stats
from src.data.tokenize_data import (
    load_sentencepiece_processor,
    processed_path,
    save_tokenized,
    tokenize_dataframe,
    tokenize_dataframe_sentencepiece,
)
from src.data.vsfc_loader import SPLITS
from src.utils.checkpoint import mark_stage_done, skip_or_run
from src.utils.logging_utils import get_logger

logger = get_logger("tokenize")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--model",
        default="phobert-v2",
        help="Tên ngắn trong config.models (phobert-v2|visobert|xlmr). Mặc định phobert-v2, giữ đúng hành vi cũ.",
    )
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    max_length = args.max_length or cfg.preprocess.max_length

    try:
        model_cfg = resolve_model(cfg, args.model)
    except ValueError as exc:
        logger.error(str(exc))
        sys.exit(1)

    root = project_root()
    interim_dir = root / cfg.paths.interim_dir
    processed_dir = root / cfg.paths.processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Giữ nguyên vị trí cache cũ cho phobert-v2 (data/processed/<split>_maxlenN.pt), vì
    # 04_train_model.py hiện tại đọc trực tiếp đường dẫn đó, không có thư mục con theo model.
    out_base = processed_path(processed_dir, args.model, "train", max_length).parent
    out_base.mkdir(parents=True, exist_ok=True)

    text_col = "seg_sentence" if model_cfg["use_segmentation"] else "norm_sentence"
    tokenizer_backend = model_cfg.get("tokenizer_backend", "transformers")
    logger.info(
        "Model=%s | HF ID=%s | use_segmentation=%s | text_col=%s | max_length=%d | tokenizer_backend=%s",
        args.model, model_cfg["pretrained_name"], model_cfg["use_segmentation"], text_col, max_length, tokenizer_backend,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["pretrained_name"])
    sp_processor = None
    if tokenizer_backend == "sentencepiece":
        # Tránh lỗi tự chuyển đổi BPE của transformers (xem docs/PROGRESS.md) - cắt
        # câu bằng SentencePieceProcessor GỐC, chỉ dùng `tokenizer` để tra id/đặc
        # biệt (bos/eos/pad) và giải mã, KHÔNG dùng tokenizer(...) để cắt câu.
        sp_processor = load_sentencepiece_processor(model_cfg["pretrained_name"])
        logger.info("[%s] Đã nạp SentencePieceProcessor gốc (%d mảnh).", args.model, sp_processor.get_piece_size())

    total_truncated, total_sentences = 0, 0

    for split in SPLITS:
        interim_path = interim_dir / f"{split}.parquet"
        if not interim_path.exists():
            logger.warning("Thiếu %s, chạy scripts/01_prepare_data.py trước. Bỏ qua split '%s'.", interim_path, split)
            continue

        out_path = processed_path(processed_dir, args.model, split, max_length)
        params = {
            "max_length": max_length,
            "model_name": args.model,
            "pretrained_name": model_cfg["pretrained_name"],
            "use_segmentation": model_cfg["use_segmentation"],
            "text_col": text_col,
            "tokenizer_backend": tokenizer_backend,
            "interim_mtime": interim_path.stat().st_mtime,
        }

        if out_path.exists() and not skip_or_run(out_base, f"tokenize_{split}_{max_length}", params, args.force):
            logger.info("[%s/%s] Đã có checkpoint tokenize tại %s, bỏ qua.", args.model, split, out_path)
            continue

        logger.info("[%s/%s] Tokenize với max_length=%d (cột='%s')...", args.model, split, max_length, text_col)
        df = pd.read_parquet(interim_path)

        if tokenizer_backend == "sentencepiece":
            texts = df[text_col].fillna("").tolist()
            lengths = pd.Series([len(sp_processor.encode(t, out_type=str)) + 2 for t in texts])  # +<s>+</s>
            n_truncated = int((lengths > max_length).sum())
            pct_truncated = round(100.0 * float((lengths > max_length).mean()), 2)
        else:
            trunc_stats = subword_length_stats(df[text_col].fillna("").tolist(), tokenizer, max_length)
            n_truncated = round(trunc_stats["pct_truncated_at_max_length"] / 100.0 * len(df))
            pct_truncated = trunc_stats["pct_truncated_at_max_length"]
        total_truncated += n_truncated
        total_sentences += len(df)
        logger.info(
            "[%s/%s] Số câu bị cắt ở max_length=%d: %d/%d (%.2f%%)",
            args.model, split, max_length, n_truncated, len(df), pct_truncated,
        )

        if tokenizer_backend == "sentencepiece":
            tensors = tokenize_dataframe_sentencepiece(df, sp_processor, tokenizer, max_length, text_col=text_col)
        else:
            tensors = tokenize_dataframe(df, tokenizer, max_length, text_col=text_col)
        save_tokenized(tensors, out_path)
        mark_stage_done(
            out_base,
            f"tokenize_{split}_{max_length}",
            params,
            extra={"out_path": str(out_path), "n_rows": len(df), "n_truncated": n_truncated},
        )
        logger.info("[%s/%s] Đã lưu checkpoint tokenize: %s", args.model, split, out_path)

    if total_sentences:
        logger.info(
            "[%s] Tổng số câu bị cắt ở max_length=%d: %d/%d (%.2f%%)",
            args.model, max_length, total_truncated, total_sentences, 100.0 * total_truncated / total_sentences,
        )


if __name__ == "__main__":
    main()
