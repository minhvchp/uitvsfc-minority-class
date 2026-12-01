"""Ghi 1 dòng vào mục "Nhật ký sau khi chốt" (append-only) của docs/PROTOCOL_REVISION.md.

Trước khi ghi, kiểm tra phần đã chốt (10.768 byte, bắt đầu từ dòng tiêu đề "# PROTOCOL_REVISION") vẫn đúng SHA-256 ghi
trong docs/PROGRESS.md; nếu lệch thì dừng. Chỉ NỐI THÊM vào cuối file. Bản phát hành có thể thêm ghi chú PHÍA TRÊN dòng
tiêu đề (2026-12-01); phần chốt vẫn kiểm được vì được tính từ dòng tiêu đề.

Cách chạy:
    python scripts/protocol_log.py --tag "Thay đổi code" --text "scripts/08b_make_relabel_random.py (mới): ..."
    python scripts/protocol_log.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

FROZEN_LEN = 10768
FROZEN_SHA256 = "a78935d7ef053dd44d047c0980286afaa02fd3ff3ddaefe3a1774e39998420e5"
PATH = Path(__file__).resolve().parent.parent / "docs" / "PROTOCOL_REVISION.md"


def verify() -> bytes:
    data = PATH.read_bytes()
    title = "# PROTOCOL_REVISION".encode("utf-8")  # dòng tiêu đề (đầu dòng): 0 trong project; > 0 nếu bản phát hành có ghi chú phía trên
    nl_title = b"\n" + title
    start = 0 if data.startswith(title) else (data.find(nl_title) + 1 if nl_title in data else -1)
    if start < 0 or hashlib.sha256(data[start:start + FROZEN_LEN]).hexdigest() != FROZEN_SHA256:
        sys.exit("LỖI: phần đã chốt của PROTOCOL_REVISION.md bị thay đổi - dừng.")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", choices=["Thay đổi code", "Sai khác"])
    ap.add_argument("--text")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    data = verify()
    if a.verify:
        print("OK: phần đã chốt khớp SHA-256.")
        return
    if not (a.tag and a.text):
        sys.exit("Cần --tag và --text.")
    ts = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M")
    line = f"- {ts} (UTC+7) [{a.tag}] {a.text.strip()}\n"
    with open(PATH, "ab") as f:
        f.write(line.encode("utf-8"))
    assert PATH.read_bytes()[: len(data)] == data
    print(line.strip())


if __name__ == "__main__":
    main()
