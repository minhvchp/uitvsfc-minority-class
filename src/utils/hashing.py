"""Mã băm dùng để chống rò rỉ giữa các lần chạy (readme_v1.md mục 12.2, 6.1)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def compute_config_hash(config_dict: dict) -> str:
    """Băm cấu hình đầy đủ (model, loss, arch, seed, lr, gamma, beta, max_length,
    tiền xử lý...) sau khi gộp. Hai run có cùng config_hash nghĩa là CÙNG cấu hình."""
    payload = json.dumps(config_dict, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def compute_code_hash(root: Path) -> str:
    """Băm toàn bộ file .py trong src/, scripts/ và config/default.yaml, để biết
    run nào chạy với phiên bản code nào (mục 6.1, env.json)."""
    root = Path(root)
    files = sorted((root / "src").rglob("*.py")) + sorted((root / "scripts").rglob("*.py"))
    config_path = root / "config" / "default.yaml"
    if config_path.exists():
        files.append(config_path)
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(root)).encode("utf-8"))
        h.update(f.read_bytes())
    return h.hexdigest()[:10]
