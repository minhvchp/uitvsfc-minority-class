"""Tập con train cho thí nghiệm "mất cân bằng vs khan hiếm" (REVISION_PLAN R1 g / R2.3,
docs/PROTOCOL_REVISION.md mục 7). Chỉ dùng cho đơn nhiệm; CHỈ lấy chỉ số trong tập train.

- Mỗi lớp c: hoán vị chỉ số train của lớp c bằng numpy.random.default_rng([data_seed, c]) rồi lấy
  n_c phần tử đầu -> tập con cố định theo data_seed (không phụ thuộc seed huấn luyện) và LỒNG NHAU
  giữa các mức (25% ⊂ 50%, 1:1 ⊂ 3:1). Trả về chỉ số tăng dần.
- undersample_ratio r: giữ nguyên lớp thiểu số m; mọi lớp khác còn min(n_c, r * n_m).
- minority_fraction f: lớp thiểu số còn round_half_up(n_m * f); mọi lớp khác giữ nguyên.
"""
from __future__ import annotations

import math

import numpy as np

MINORITY_CLASS = {"sentiment": 1, "topic": 3}  # Trung lập, Khác


def target_counts(labels: np.ndarray, task: str, num_classes: int, undersample_ratio: int | None = None,
                  minority_fraction: float | None = None) -> dict[int, int]:
    if (undersample_ratio is None) == (minority_fraction is None):
        raise ValueError("Chọn đúng MỘT trong undersample_ratio / minority_fraction.")
    counts = {c: int((labels == c).sum()) for c in range(num_classes)}
    m = MINORITY_CLASS[task]
    if undersample_ratio is not None:
        cap = int(undersample_ratio) * counts[m]
        return {c: (n if c == m else min(n, cap)) for c, n in counts.items()}
    return {c: (int(math.floor(n * float(minority_fraction) + 0.5)) if c == m else n) for c, n in counts.items()}


def make_train_subset(labels, task: str, num_classes: int, undersample_ratio: int | None = None,
                      minority_fraction: float | None = None, data_seed: int = 2026) -> tuple[np.ndarray, dict]:
    labels = np.asarray(labels)
    tgt = target_counts(labels, task, num_classes, undersample_ratio, minority_fraction)
    chosen = []
    for c in range(num_classes):
        idx_c = np.flatnonzero(labels == c)
        perm = np.random.default_rng([int(data_seed), c]).permutation(idx_c)
        chosen.append(perm[: tgt[c]])
    idx = np.sort(np.concatenate(chosen))
    return idx, {c: int((labels[idx] == c).sum()) for c in range(num_classes)}
