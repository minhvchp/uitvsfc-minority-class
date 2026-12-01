"""Tiện ích checkpoint dùng chung cho toàn pipeline.

Nguyên tắc: mỗi giai đoạn (tiền xử lý, tokenize, train, ...) ghi một file
".done.json" cạnh kết quả của nó. Lần chạy sau, nếu file .done.json tồn tại
và tham số đầu vào (params_hash) không đổi thì script sẽ BỎ QUA và tái sử
dụng kết quả cũ, trừ khi truyền --force.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def params_hash(params: dict[str, Any]) -> str:
    payload = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def stage_done_path(out_dir: str | Path, stage_name: str) -> Path:
    return Path(out_dir) / f".{stage_name}.done.json"


def is_stage_done(out_dir: str | Path, stage_name: str, params: dict[str, Any]) -> bool:
    marker = stage_done_path(out_dir, stage_name)
    if not marker.exists():
        return False
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return record.get("params_hash") == params_hash(params)


def mark_stage_done(out_dir: str | Path, stage_name: str, params: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    marker = stage_done_path(out_dir, stage_name)
    marker.parent.mkdir(parents=True, exist_ok=True)
    record = {"params_hash": params_hash(params), "params": params}
    if extra:
        record.update(extra)
    marker.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def skip_or_run(out_dir: str | Path, stage_name: str, params: dict[str, Any], force: bool = False) -> bool:
    """Trả về True nếu NÊN CHẠY (chưa có checkpoint hợp lệ hoặc force=True)."""
    if force:
        return True
    return not is_stage_done(out_dir, stage_name, params)
