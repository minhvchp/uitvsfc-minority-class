"""Hướng B (readme.md 2.4): PhoBERT-v2 + 1 head, huấn luyện riêng cho từng nhiệm vụ."""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class PhoBertSingleTaskClassifier(nn.Module):
    def __init__(
        self,
        pretrained_name: str = "vinai/phobert-base-v2",
        num_labels: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_vector = outputs.last_hidden_state[:, 0, :]
        cls_vector = self.dropout(cls_vector)
        return self.classifier(cls_vector)

    @staticmethod
    def compute_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return nn.CrossEntropyLoss()(logits, labels)
