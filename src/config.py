"""Nạp cấu hình YAML thành đối tượng dễ dùng (dict-like, hỗ trợ dot-access)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dict hỗ trợ truy cập bằng dấu chấm, đệ quy cho dict con."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def load_config(path: str | Path = "config/default.yaml", overrides: dict | None = None) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = Config(copy.deepcopy(raw))
    if overrides:
        _deep_update(cfg, overrides)
    return cfg


def _deep_update(base: dict, updates: dict) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_model(cfg: "Config", model_name: str) -> dict:
    """Tìm mục model theo tên ngắn trong cfg.models (readme_v1.md mục 4.1)."""
    for m in cfg.models:
        if m["name"] == model_name:
            return m
    valid = ", ".join(m["name"] for m in cfg.models)
    raise ValueError(f"Không tìm thấy model '{model_name}' trong config.models. Các model hợp lệ: {valid}")
