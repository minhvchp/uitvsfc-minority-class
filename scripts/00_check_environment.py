"""Kiểm tra môi trường trước khi chạy pipeline: GPU, Java (cho VnCoreNLP), thư viện.

Cách chạy:
    python scripts/00_check_environment.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def check_python_packages():
    print("--- Thư viện Python ---")
    for pkg in ["torch", "transformers", "sklearn", "pandas", "py_vncorenlp", "streamlit"]:
        try:
            mod = __import__(pkg)
            version = getattr(mod, "__version__", "?")
            print(f"  [OK] {pkg} ({version})")
        except ImportError:
            print(f"  [THIẾU] {pkg} -> pip install -r requirements.txt")


def check_torch_device():
    print("--- PyTorch / GPU ---")
    import torch

    print(f"  torch={torch.__version__}")
    if torch.cuda.is_available():
        print(f"  [OK] CUDA khả dụng: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"  VRAM: {props.total_memory / 1024**3:.1f} GB")
        print("  Gợi ý: nếu VRAM < 8GB, giảm batch_size trong config/default.yaml (vd: 8).")
    else:
        print("  [CẢNH BÁO] Không có GPU -> huấn luyện PhoBERT sẽ RẤT CHẬM trên CPU.")
        print("  Gợi ý: dùng Google Colab/Kaggle (có GPU) để train, hoặc giảm max_length/batch_size.")


def check_java():
    print("--- Java (bắt buộc cho VnCoreNLP) ---")
    java_path = shutil.which("java")
    if not java_path:
        print("  [THIẾU] Không tìm thấy 'java' trong PATH. Cài JDK 8+ rồi thử lại.")
        return
    try:
        result = subprocess.run(["java", "-version"], capture_output=True, text=True, timeout=10)
        version_line = (result.stderr or result.stdout).splitlines()[0]
        print(f"  [OK] {java_path} ({version_line})")
    except Exception as exc:  # noqa: BLE001
        print(f"  [LỖI] Không chạy được java -version: {exc}")


if __name__ == "__main__":
    check_python_packages()
    check_torch_device()
    check_java()
