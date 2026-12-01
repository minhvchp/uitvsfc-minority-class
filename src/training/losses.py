"""Các hàm loss xử lý mất cân bằng lớp (readme_v1.md mục 4.2).

Nguyên tắc chống rò rỉ (mục 12.1): mọi trọng số/đếm nhãn ở đây CHỈ được tính từ
tập train, không bao giờ từ dev/test. Caller (Trainer) chịu trách nhiệm chỉ
truyền nhãn train vào các hàm `*_weights`/`*_sampler_weights`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler

LOSS_NAMES = ("ce", "weighted_ce", "focal", "cb", "oversample")


def class_counts_from_labels(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Số lượng mẫu mỗi lớp (0..num_classes-1), kể cả lớp không xuất hiện (count=0) -
    quan trọng khi debug chỉ lấy vài trăm câu, có thể thiếu hẳn lớp thiểu số."""
    counts = torch.zeros(num_classes, dtype=torch.long)
    for c in range(num_classes):
        counts[c] = int((labels == c).sum().item())
    return counts


def inverse_freq_weights(counts: torch.Tensor) -> torch.Tensor:
    """weighted_ce: w_c = N / (K * n_c), chuẩn hoá để trung bình bằng 1."""
    n = counts.sum().float()
    k = len(counts)
    w = n / (k * counts.float().clamp(min=1))
    return w / w.mean()


def class_balanced_weights(counts: torch.Tensor, beta: float) -> torch.Tensor:
    """cb (Cui et al., 2019): w_c = (1-beta)/(1-beta^n_c), chuẩn hoá để tổng bằng K."""
    counts_f = counts.float().clamp(min=1)
    w = (1.0 - beta) / (1.0 - torch.pow(torch.tensor(beta), counts_f))
    return w / w.sum() * len(counts)


class FocalLoss(nn.Module):
    """Focal loss KHÔNG dùng alpha (mục 4.2), để tách riêng tác dụng của gamma."""

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        log_pt = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1 - pt) ** self.gamma) * log_pt
        return loss.mean()


def compute_class_weights(loss_name: str, counts: torch.Tensor, beta: float = 0.9999) -> torch.Tensor | None:
    """Trả về tensor trọng số lớp cho weighted_ce/cb, None cho các loss khác
    (ce/focal/oversample không cần trọng số lớp gắn vào CrossEntropyLoss)."""
    if loss_name == "weighted_ce":
        return inverse_freq_weights(counts)
    if loss_name == "cb":
        return class_balanced_weights(counts, beta)
    return None


def build_loss_fn(loss_name: str, class_weights: torch.Tensor | None = None, gamma: float = 2.0):
    """Trả về callable(logits, labels) -> loss (scalar)."""
    if loss_name not in LOSS_NAMES:
        raise ValueError(f"Không hỗ trợ --loss={loss_name}. Chọn trong {LOSS_NAMES}.")
    if loss_name == "focal":
        return FocalLoss(gamma=gamma)
    # ce và oversample: CE thường (oversample xử lý mất cân bằng bằng sampler, không phải loss).
    # weighted_ce/cb: CE có trọng số lớp.
    return nn.CrossEntropyLoss(weight=class_weights)


def _per_sample_inverse_freq(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = class_counts_from_labels(labels, num_classes).float()
    inv = 1.0 / counts.clamp(min=1)
    w = inv[labels]
    return w / w.mean()


def oversample_sampler_weights(
    arch: str,
    sentiment_labels: torch.Tensor,
    topic_labels: torch.Tensor,
    num_sentiment_labels: int,
    num_topic_labels: int,
) -> torch.Tensor:
    """Trọng số mẫu cho WeightedRandomSampler (mục 4.2, --loss oversample).
    - Đơn nhiệm: trọng số mẫu = 1/n của nhãn nhiệm vụ đó (đã chuẩn hoá về trung bình 1;
      việc chuẩn hoá không đổi phân phối lấy mẫu vì chỉ là hằng số nhân chung).
    - Đa nhiệm: trọng số mẫu = max(w_sent, w_topic), MỖI VẾ đã chuẩn hoá về trung bình 1
      TRƯỚC khi lấy max, để hai vế có cùng thang đo (nếu không chuẩn hoá, nhiệm vụ có
      nhiều lớp/mất cân bằng mạnh hơn sẽ luôn áp đảo max một cách không công bằng).
    """
    if arch == "multitask":
        w_sent = _per_sample_inverse_freq(sentiment_labels, num_sentiment_labels)
        w_topic = _per_sample_inverse_freq(topic_labels, num_topic_labels)
        return torch.maximum(w_sent, w_topic)
    if arch == "sentiment":
        return _per_sample_inverse_freq(sentiment_labels, num_sentiment_labels)
    return _per_sample_inverse_freq(topic_labels, num_topic_labels)


def build_weighted_sampler(weights: torch.Tensor, generator: torch.Generator) -> WeightedRandomSampler:
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True, generator=generator)
