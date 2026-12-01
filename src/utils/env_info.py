"""Thu thập thông tin môi trường cho env.json của mỗi run (readme_v1.md mục 6.1)."""
from __future__ import annotations

import platform
import shutil
from datetime import datetime, timezone

import torch
import transformers


def gather_env_info(code_hash: str, start_time: float, end_time: float) -> dict:
    info: dict = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "os": platform.platform(),
        "code_hash": code_hash,
        "start_time": datetime.fromtimestamp(start_time, tz=timezone.utc).isoformat(),
        "end_time": datetime.fromtimestamp(end_time, tz=timezone.utc).isoformat(),
        "duration_sec": round(end_time - start_time, 1),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_vram_gb"] = round(props.total_memory / 1024**3, 1)
        info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    else:
        info["gpu_name"] = None
        info["gpu_vram_gb"] = None
        info["peak_vram_gb"] = None
    free_gb = shutil.disk_usage(".").free / 1024**3
    info["disk_free_gb"] = round(free_gb, 1)
    return info
