"""Hướng A (readme.md 2.4): 1 encoder PhoBERT-v2, 2 head phân loại song song."""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class PhoBertMultiTaskClassifier(nn.Module):
    def __init__(
        self,
        pretrained_name: str = "vinai/phobert-base-v2",
        num_sentiment_labels: int = 3,
        num_topic_labels: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.sentiment_head = nn.Linear(hidden_size, num_sentiment_labels)
        self.topic_head = nn.Linear(hidden_size, num_topic_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_vector = outputs.last_hidden_state[:, 0, :]  # token <s> ~ [CLS]
        cls_vector = self.dropout(cls_vector)
        sentiment_logits = self.sentiment_head(cls_vector)
        topic_logits = self.topic_head(cls_vector)
        return sentiment_logits, topic_logits

    @staticmethod
    def compute_loss(sentiment_logits, topic_logits, sentiment_labels, topic_labels):
        loss_fn = nn.CrossEntropyLoss()
        loss_sentiment = loss_fn(sentiment_logits, sentiment_labels)
        loss_topic = loss_fn(topic_logits, topic_labels)
        return loss_sentiment + loss_topic, loss_sentiment, loss_topic
