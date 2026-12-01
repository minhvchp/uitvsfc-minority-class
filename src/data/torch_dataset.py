from __future__ import annotations

import torch
from torch.utils.data import Dataset


class VSFCTensorDataset(Dataset):
    """Dataset đơn giản bọc dict tensor đã tokenize sẵn (xem tokenize_data.py)."""

    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.tensors = tensors
        self._len = tensors["input_ids"].shape[0]

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {key: value[idx] for key, value in self.tensors.items()}
