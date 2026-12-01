"""BƯỚC 1: Nạp dữ liệu thô UIT-VSFC -> chuẩn hoá -> tách từ VnCoreNLP.

Checkpoint: data/interim/<split>.parquet (+ .prepare_data.done.json).
Chạy lại không làm lại nếu dữ liệu thô và tham số tiền xử lý không đổi.
Dùng --force để buộc chạy lại (ví dụ khi đổi cách chuẩn hoá).

Ngoài ra còn xuất thống kê dữ liệu chi tiết (readme_v1.md, Bước 1):
    data/interim/stats.json            - thống kê gộp, dễ đọc bằng mắt
    data/interim/test_overlap_ids.json - chỉ số câu test trùng với train (không xoá, chỉ để đánh giá thêm)
    runs/_data_stats/*.csv             - từng bảng riêng, dùng cho make_tables.py/make_figures.py sau này

Cách chạy:
    python scripts/01_prepare_data.py
    python scripts/01_prepare_data.py --force
    python scripts/01_prepare_data.py --splits train dev
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from transformers import AutoTokenizer

from src.config import load_config, project_root
from src.data.normalize import normalize_series
from src.data.segment import segment_texts
from src.data.stats import (
    OFFICIAL_COUNTS,
    add_strong_norm_column,
    check_official_counts,
    crosstab_sentiment_topic,
    duplicate_summary,
    label_distribution,
    subword_length_stats,
    word_length_stats,
)
from src.data.vsfc_loader import SPLITS, load_split
from src.utils.checkpoint import mark_stage_done, skip_or_run
from src.utils.logging_utils import get_logger

logger = get_logger("prepare_data")


def _raw_fingerprint(raw_dir: Path, split: str) -> dict:
    split_dir = raw_dir / split
    files = ["sents.txt", "sentiments.txt", "topics.txt"] if split_dir.exists() else [f"{split}.csv"]
    base = split_dir if split_dir.exists() else raw_dir
    fp = {}
    for fname in files:
        p = base / fname
        if p.exists():
            stat = p.stat()
            fp[fname] = {"size": stat.st_size, "mtime": stat.st_mtime}
    return fp


def prepare_split(cfg, split: str, force: bool) -> None:
    root = project_root()
    raw_dir = root / cfg.paths.raw_dir
    interim_dir = root / cfg.paths.interim_dir
    interim_dir.mkdir(parents=True, exist_ok=True)
    out_path = interim_dir / f"{split}.parquet"

    params = {
        "lowercase": cfg.preprocess.lowercase,
        "raw_fingerprint": _raw_fingerprint(raw_dir, split),
    }

    if out_path.exists() and not skip_or_run(interim_dir, f"prepare_{split}", params, force):
        logger.info("[%s] Đã có checkpoint hợp lệ tại %s, bỏ qua.", split, out_path)
        return

    logger.info("[%s] Nạp dữ liệu thô...", split)
    df = load_split(raw_dir, split)

    logger.info("[%s] Chuẩn hoá %d câu...", split, len(df))
    # norm_sentence: đã chuẩn hoá (Unicode NFC, chữ thường, khoảng trắng) nhưng CHƯA tách từ -
    # dùng trực tiếp cho ViSoBERT và XLM-R (readme_v1.md Bước 1, "Lưu thêm bản câu...chưa tách từ").
    df["norm_sentence"] = normalize_series(df["sentence"], lowercase=cfg.preprocess.lowercase)

    logger.info("[%s] Tách từ VnCoreNLP (có thể mất vài phút lần đầu)...", split)
    df["seg_sentence"] = segment_texts(df["norm_sentence"].tolist(), root / cfg.paths.vncorenlp_dir)

    df.to_parquet(out_path, index=False)
    mark_stage_done(interim_dir, f"prepare_{split}", params, extra={"n_rows": len(df), "out_path": str(out_path)})
    logger.info("[%s] Đã lưu checkpoint: %s (%d dòng)", split, out_path, len(df))


def compute_and_save_stats(cfg) -> None:
    root = project_root()
    interim_dir = root / cfg.paths.interim_dir
    out_dir = root / "runs" / "_data_stats"
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        path = interim_dir / f"{split}.parquet"
        if not path.exists():
            logger.warning("Thiếu %s, bỏ qua thống kê split '%s'.", path, split)
            continue
        dfs[split] = pd.read_parquet(path)

    if not dfs:
        logger.warning("Không có split nào để thống kê.")
        return

    # --- Đối chiếu số câu với số liệu công bố UIT-VSFC. Lệch thì DỪNG LẠI (mục 2 nguyên tắc). ---
    n_sentences = {split: len(df) for split, df in dfs.items()}
    errors = check_official_counts(n_sentences)
    if errors:
        for e in errors:
            logger.error("LỆCH SỐ CÂU SO VỚI UIT-VSFC CÔNG BỐ: %s", e)
        logger.error(
            "DỪNG LẠI: số câu không khớp số liệu công bố UIT-VSFC (train %d / dev %d / test %d). "
            "Hãy kiểm tra lại dữ liệu thô trong '%s' rồi chạy lại trước khi tiếp tục sang bước sau.",
            OFFICIAL_COUNTS["train"], OFFICIAL_COUNTS["dev"], OFFICIAL_COUNTS["test"], cfg.paths.raw_dir,
        )
        sys.exit(1)

    sentiment_names = cfg.labels.sentiment
    topic_names = cfg.labels.topic

    # --- Tải tokenizer của từng mô hình khai báo trong config.models, dùng cho thống kê subword. ---
    tokenizers = {}
    for m in cfg.models:
        logger.info("Nạp tokenizer cho '%s' (%s)...", m["name"], m["pretrained_name"])
        tokenizers[m["name"]] = AutoTokenizer.from_pretrained(m["pretrained_name"])

    stats: dict = {}
    label_rows, length_words_rows, length_subword_rows = [], [], []

    for split, df in dfs.items():
        split_stats: dict = {
            "n_sentences": len(df),
            "sentiment_distribution": label_distribution(df, "sentiment_label", sentiment_names),
            "topic_distribution": label_distribution(df, "topic_label", topic_names),
            "length_words": word_length_stats(df),
            "length_subword": {},
        }
        for name, val in split_stats["sentiment_distribution"].items():
            label_rows.append({"split": split, "task": "sentiment", "label": name, **val})
        for name, val in split_stats["topic_distribution"].items():
            label_rows.append({"split": split, "task": "topic", "label": name, **val})
        length_words_rows.append({"split": split, **split_stats["length_words"]})

        for m in cfg.models:
            # PhoBERT cần câu đã tách từ; ViSoBERT/XLM-R dùng câu chuẩn hoá chưa tách từ (mục 4.1).
            text_col = "seg_sentence" if m["use_segmentation"] else "norm_sentence"
            sub_stats = subword_length_stats(
                df[text_col].fillna("").tolist(), tokenizers[m["name"]], cfg.preprocess.max_length
            )
            split_stats["length_subword"][m["name"]] = sub_stats
            length_subword_rows.append({"split": split, "model": m["name"], **sub_stats})

        stats[split] = split_stats

    # --- Bảng chéo cảm xúc x chủ đề trên train. ---
    if "train" in dfs:
        ct = crosstab_sentiment_topic(dfs["train"], sentiment_names, topic_names)
        stats["train_crosstab_sentiment_topic"] = ct.to_dict()
        ct.to_csv(out_dir / "crosstab_train_sentiment_topic.csv", encoding="utf-8-sig")

    # --- Câu trùng train-dev, train-test, ở 2 mức: exact và strong_normalized. KHÔNG xoá câu nào. ---
    duplicate_rows = []
    overlap_ids: dict = {}
    if "train" in dfs:
        df_train_sn = add_strong_norm_column(dfs["train"])
        for other_split in ("dev", "test"):
            if other_split not in dfs:
                continue
            df_other_sn = add_strong_norm_column(dfs[other_split])
            pair_name = f"train_{other_split}"
            stats.setdefault("duplicates", {})[pair_name] = {}
            overlap_ids[other_split] = {}
            for level in ("exact", "strong_normalized"):
                summary = duplicate_summary(df_train_sn, df_other_sn, level)
                ids = summary.pop("other_idx_duplicated")
                stats["duplicates"][pair_name][level] = summary
                duplicate_rows.append({"pair": pair_name, "level": level, **summary})
                overlap_ids[other_split][level] = ids

    # --- Chỉ lưu chỉ số câu TEST bị trùng (phục vụ bảng T9: đánh giá thêm trên test đã loại trùng). ---
    if "test" in overlap_ids:
        exact_ids = overlap_ids["test"]["exact"]
        norm_ids = overlap_ids["test"]["strong_normalized"]
        union_ids = sorted(set(exact_ids) | set(norm_ids))
        test_overlap_path = root / cfg.paths.interim_dir / "test_overlap_ids.json"
        test_overlap_path.write_text(
            json.dumps(
                {
                    "n_test_total": n_sentences.get("test"),
                    "exact": exact_ids,
                    "strong_normalized": norm_ids,
                    "union": union_ids,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(
            "Đã lưu %s (exact=%d, strong_normalized=%d, union=%d câu test trùng với train).",
            test_overlap_path, len(exact_ids), len(norm_ids), len(union_ids),
        )

    # --- Ghi lại kết quả đối chiếu số câu (đã kiểm tra PASS ở trên) vào stats + CSV. ---
    official_rows = []
    stats["official_count_check"] = {}
    for split, expected in OFFICIAL_COUNTS.items():
        actual = n_sentences.get(split)
        match = actual == expected
        stats["official_count_check"][split] = {
            "n_sentences": actual,
            "official_count": expected,
            "match": match,
        }
        official_rows.append(
            {"split": split, "n_sentences": actual, "official_count": expected, "match": match}
        )

    stats_path = interim_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Đã lưu thống kê dữ liệu: %s", stats_path)

    pd.DataFrame(label_rows).to_csv(out_dir / "label_distribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(length_words_rows).to_csv(out_dir / "length_words.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(length_subword_rows).to_csv(out_dir / "length_subword.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(duplicate_rows).to_csv(out_dir / "duplicates_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(official_rows).to_csv(out_dir / "official_count_check.csv", index=False, encoding="utf-8-sig")
    logger.info("Đã lưu các bảng CSV thống kê tại: %s", out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    for split in args.splits:
        prepare_split(cfg, split, args.force)
    compute_and_save_stats(cfg)


if __name__ == "__main__":
    main()
