"""Nạp bộ dữ liệu UIT-VSFC.

Định dạng gốc (bản phân phối chính thức của nhóm UIT-NLP) cho mỗi tập
train/dev/test là 3 file văn bản, mỗi dòng tương ứng 1 câu:
    sents.txt        - câu phản hồi
    sentiments.txt   - nhãn cảm xúc (0=Tiêu cực, 1=Trung lập, 2=Tích cực)
    topics.txt       - nhãn chủ đề (0=Giảng viên, 1=CTĐT-môn học, 2=CSVC, 3=Khác)

Cấu trúc thư mục kỳ vọng (đặt theo config.paths.raw_dir, mặc định
"data/raw/UIT-VSFC"):
    UIT-VSFC/
        train/sents.txt, sentiments.txt, topics.txt
        dev/sents.txt, sentiments.txt, topics.txt
        test/sents.txt, sentiments.txt, topics.txt

Nếu bạn có dữ liệu ở dạng CSV (cột: sentence, sentiment, topic), đặt file
"train.csv"/"dev.csv"/"test.csv" trong raw_dir, loader sẽ tự nhận.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SPLITS = ("train", "dev", "test")


def _load_split_from_txt(split_dir: Path) -> pd.DataFrame:
    sents = _read_lines(split_dir / "sents.txt")
    sentiments = _read_lines(split_dir / "sentiments.txt")
    topics = _read_lines(split_dir / "topics.txt")
    if not (len(sents) == len(sentiments) == len(topics)):
        raise ValueError(
            f"Số dòng không khớp trong {split_dir}: "
            f"sents={len(sents)}, sentiments={len(sentiments)}, topics={len(topics)}"
        )
    return pd.DataFrame(
        {
            "sentence": sents,
            "sentiment_label": [int(x) for x in sentiments],
            "topic_label": [int(x) for x in topics],
        }
    )


def _read_lines(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy {path}")
    with open(path, "r", encoding="utf-8-sig") as f:
        return [line.strip() for line in f if line.strip() != ""]


def _load_split_from_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"sentence", "sentiment", "topic"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} thiếu cột: {missing}")
    df = df.rename(columns={"sentiment": "sentiment_label", "topic": "topic_label"})
    df["sentiment_label"] = df["sentiment_label"].astype(int)
    df["topic_label"] = df["topic_label"].astype(int)
    return df[["sentence", "sentiment_label", "topic_label"]]


def load_split(raw_dir: str | Path, split: str) -> pd.DataFrame:
    if split not in SPLITS:
        raise ValueError(f"split phải thuộc {SPLITS}, nhận '{split}'")
    raw_dir = Path(raw_dir)

    csv_path = raw_dir / f"{split}.csv"
    if csv_path.exists():
        return _load_split_from_csv(csv_path)

    split_dir = raw_dir / split
    if split_dir.exists():
        return _load_split_from_txt(split_dir)

    raise FileNotFoundError(
        f"Không tìm thấy dữ liệu cho split '{split}' trong {raw_dir}. "
        f"Hãy đặt thư mục '{split}/' chứa sents.txt/sentiments.txt/topics.txt, "
        f"hoặc file '{split}.csv' với cột sentence,sentiment,topic."
    )


def load_all_splits(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    return {split: load_split(raw_dir, split) for split in SPLITS}
