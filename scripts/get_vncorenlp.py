"""Tải VnCoreNLP (jar + mô hình tách từ) vào thư mục `paths.vncorenlp_dir` (mặc định vncorenlp/), không cần `wget`.

Lý do (B4, 2026-12-01): py_vncorenlp.download_model() gọi `wget` qua os.system; Windows không có wget nên việc tải tự động
thất bại (FileNotFoundError khi chuyển VnCoreNLP-1.2.jar). Script này tải đúng các file cần cho tách từ (annotators=["wseg"])
từ kho chính thức https://github.com/vncorenlp/VnCoreNLP bằng urllib và kiểm SHA-256 với bản đã dùng cho mọi run của bài.
Chạy một lần trước scripts/01_prepare_data.py:  python scripts/get_vncorenlp.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, project_root

BASE = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/"
FILES = {  # đường dẫn tương đối -> SHA-256 của bản đã dùng
    "VnCoreNLP-1.2.jar": "9e2811cdbc2ddfc71d04be5dc36e185c88dcd1ad4d5d69e4ff2e1369dccf7793",
    "models/wordsegmenter/vi-vocab": "0a47c5b55bbce163029d37730a67b9479740388695c29c106c112b815613eaa5",
    "models/wordsegmenter/wordsegmenter.rdr": "9e62f96bd93e37a24f364238e8d8ae986fa5dad6dbc9f4eae622ab3651b7fa06",
}
OTHER_DIRS = ["models/dep", "models/ner", "models/postagger"]  # py_vncorenlp chỉ kiểm thư mục tồn tại; wseg không cần nội dung


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    cfg = load_config("config/default.yaml")
    d = project_root() / cfg.paths.vncorenlp_dir
    for sub in ["models/wordsegmenter", *OTHER_DIRS]:
        (d / sub).mkdir(parents=True, exist_ok=True)
    bad = 0
    for rel, h in FILES.items():
        p = d / rel
        if p.exists() and sha(p) == h:
            print(f"[có sẵn] {rel}")
            continue
        print(f"[tải] {BASE + rel}")
        tmp = p.with_suffix(p.suffix + ".part")
        urllib.request.urlretrieve(BASE + rel, tmp)
        got = sha(tmp)
        if got != h:
            print(f"  LỖI SHA-256: {got} != {h} (không dùng file này)"); bad += 1; tmp.unlink(); continue
        tmp.replace(p)
    print("XONG: VnCoreNLP sẵn sàng tại", d) if not bad else sys.exit(f"{bad} file lỗi SHA-256.")


if __name__ == "__main__":
    main()
