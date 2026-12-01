"""Sinh tên run và cấu hình gộp đầy đủ (dùng chung bởi 04_train_model.py và
run_all.py, để hai nơi không bao giờ tính lệch nhau - readme_v1.md Bước 3, 5)."""
from __future__ import annotations


def format_lr_suffix(lr: float) -> str:
    mantissa, exp = f"{lr:.0e}".split("e")
    return f"{mantissa}e{int(exp)}"


def format_num_suffix(x: float) -> str:
    """0.5 -> '0.5', 1.0 -> '1', 3.0 -> '3', 0.999 -> '0.999', 0.99999 -> '0.99999'."""
    return f"{x:g}" if abs(x) >= 1e-4 else repr(x)


def build_suffixes(focal_gamma: float | None = None, cb_beta: float | None = None, undersample_ratio: int | None = None,
                   minority_fraction: float | None = None, run_suffix: str | None = None) -> list[str]:
    """Hậu tố tên run theo REVISION_PLAN R2.2, thứ tự cố định: g, b, us, minfrac, hw (sau lr)."""
    out = []
    if focal_gamma is not None:
        out.append(f"g{format_num_suffix(focal_gamma)}")
    if cb_beta is not None:
        out.append(f"b{format_num_suffix(cb_beta)}")
    if undersample_ratio is not None:
        out.append(f"us{int(undersample_ratio)}to1")
    if minority_fraction is not None:
        out.append(f"minfrac{format_num_suffix(minority_fraction)}")
    if run_suffix:
        out.append(run_suffix)
    return out


def build_run_name(arch: str, model_name: str, loss_name: str, seed: int, lr: float | None = None,
                   suffixes: list[str] | None = None) -> str:
    """lr khác None chỉ khi --lr được truyền TAY (Giai đoạn 0 / dò lr) -> thêm hậu tố __lr{...}.
    suffixes (bản sửa): các hậu tố khác theo build_suffixes(), nối sau __lr."""
    name = f"{arch}__{model_name}__{loss_name}__s{seed}"
    if lr is not None:
        name += f"__lr{format_lr_suffix(lr)}"
    for s in suffixes or []:
        name += f"__{s}"
    return name


def build_run_config(
    cfg,
    arch: str,
    model_name: str,
    model_cfg: dict,
    loss_name: str,
    seed: int,
    lr: float,
    max_length: int,
    debug: bool = False,
    extra: dict | None = None,
) -> dict:
    """Cấu hình đầy đủ sau khi gộp (base config + tham số của run này), dùng để
    tính config_hash (mục 12.2) và ghi vào config.yaml (mục 6.1). `lr` ở đây LUÔN
    là giá trị số thực tế sẽ dùng để train (không phải cờ bật/tắt hậu tố).
    extra (bản sửa): các khoá mới (vd. train_subset, run_suffix) CHỈ được thêm khi khác rỗng,
    để config_hash của mọi run cũ (không dùng tuỳ chọn mới) giữ nguyên."""
    out = {
        "arch": arch,
        "model_name": model_name,
        "pretrained_name": model_cfg["pretrained_name"],
        "use_segmentation": model_cfg["use_segmentation"],
        "loss": loss_name,
        "seed": seed,
        "learning_rate": lr,
        "max_length": max_length,
        "debug": bool(debug),
        "preprocess": dict(cfg.preprocess),
        "train": {k: v for k, v in dict(cfg.train).items() if k != "experiment_name"},
        "loss_params": {"focal_gamma": cfg.loss.focal_gamma, "cb_beta": cfg.loss.cb_beta},
        "labels": {"sentiment": list(cfg.labels.sentiment), "topic": list(cfg.labels.topic)},
        "num_labels": {"sentiment": cfg.model.num_sentiment_labels, "topic": cfg.model.num_topic_labels},
        "dropout": cfg.model.dropout,
        "init_source": model_cfg["pretrained_name"],
    }
    for k, v in (extra or {}).items():
        if v not in (None, {}, ""):
            out[k] = v
    return out
