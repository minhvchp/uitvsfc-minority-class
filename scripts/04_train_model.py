"""BƯỚC 3: Fine-tune PhoBERT-v2/ViSoBERT/XLM-R (multitask hoặc single-task),
chọn phương pháp xử lý mất cân bằng lớp (--loss), tự sinh tên run, tự đánh giá
trên dev+test sau khi train (readme_v1.md Bước 3).

Checkpoint: checkpoints/<run_name>/{last.pt, best.safetensors, best_meta.json}
Log:        runs/<run_name>/{config.yaml, env.json, train.log, history.jsonl,
                              STATUS, metrics_dev.json, metrics_test.json,
                              predictions_dev.csv, predictions_test.csv,
                              errors_test_<task>.csv, confusion_<task>.png}
Chạy lại cùng run_name (cùng arch/model/loss/seed/lr) sẽ TỰ RESUME từ last.pt,
hoặc TỰ BỎ QUA nếu đã chạy xong. Đổi cấu hình mà không dùng --force sẽ bị từ
chối (xem src/training/trainer.py::ConfigMismatchError).

--debug: lấy 256 câu train, 128 câu dev/test, chạy 1 epoch, ghi vào runs/_debug/
và checkpoints/_debug/ (không đụng tới run thật cùng tên).

Cách chạy:
    python scripts/04_train_model.py --arch multitask
    python scripts/04_train_model.py --arch multitask --loss focal --seed 42 --debug
    python scripts/04_train_model.py --arch sentiment --model visobert --loss cb --seed 43
    python scripts/04_train_model.py --arch multitask --loss ce --lr 3e-5   # Giai đoạn 0
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.config import load_config, project_root, resolve_model
from src.data.tokenize_data import load_tokenized, processed_path, subsample_tensors
from src.data.torch_dataset import VSFCTensorDataset
from src.evaluation.evaluate import evaluate_and_save
from src.models.multitask_model import PhoBertMultiTaskClassifier
from src.models.single_task_model import PhoBertSingleTaskClassifier
from src.training.losses import LOSS_NAMES
from src.data.train_subset import make_train_subset
from src.training.run_config import build_run_config, build_run_name, build_suffixes
from src.training.trainer import Trainer, load_safetensors_for_inference
from src.utils.env_info import gather_env_info
from src.utils.hashing import compute_code_hash, compute_config_hash
from src.utils.logging_utils import attach_run_file_handler, get_logger
from src.utils.seed import set_seed

logger = get_logger("train_model")

DEBUG_N_TRAIN = 256
DEBUG_N_DEV = 128
DEBUG_N_TEST = 128


def build_model(arch: str, model_cfg: dict, cfg):
    pretrained_name = model_cfg["pretrained_name"]
    if arch == "multitask":
        return PhoBertMultiTaskClassifier(
            pretrained_name=pretrained_name,
            num_sentiment_labels=cfg.model.num_sentiment_labels,
            num_topic_labels=cfg.model.num_topic_labels,
            dropout=cfg.model.dropout,
        )
    num_labels = cfg.model.num_sentiment_labels if arch == "sentiment" else cfg.model.num_topic_labels
    return PhoBertSingleTaskClassifier(pretrained_name=pretrained_name, num_labels=num_labels, dropout=cfg.model.dropout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--arch", choices=["multitask", "sentiment", "topic"], default=None)
    parser.add_argument("--model", default="phobert-v2", help="Tên ngắn trong config.models.")
    parser.add_argument("--loss", choices=list(LOSS_NAMES), default="ce")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="Để trống thì lấy train.learning_rate trong config.")
    parser.add_argument("--experiment_name", default=None, help="Ghi đè tên run tự sinh (tuỳ chọn).")
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--debug", action="store_true", help="256 câu train / 128 dev / 128 test, 1 epoch, ghi vào runs/_debug.")
    parser.add_argument("--force", action="store_true", help="Xoá run cũ (nếu có) và chạy lại từ đầu.")
    # --- Bản sửa (REVISION_PLAN R2.2-R2.4). Mọi tuỳ chọn dưới đây đều vào tên run (hậu tố) và config_hash.
    parser.add_argument("--focal_gamma", type=float, default=None, help="Ghi đè loss.focal_gamma; hậu tố __g<γ>.")
    parser.add_argument("--cb_beta", type=float, default=None, help="Ghi đè loss.cb_beta; hậu tố __b<β>.")
    parser.add_argument("--undersample_ratio", type=int, choices=[1, 3], default=None,
                        help="Chỉ đơn nhiệm: giữ lớp thiểu số, mọi lớp khác còn tối đa r × n_thiểu_số; hậu tố __us<r>to1.")
    parser.add_argument("--minority_fraction", type=float, choices=[0.25, 0.5], default=None,
                        help="Chỉ đơn nhiệm: lớp thiểu số còn f × n; hậu tố __minfrac<f>.")
    parser.add_argument("--data_seed", type=int, default=2026, help="Seed rút tập con train (cố định cho mọi seed huấn luyện).")
    parser.add_argument("--run_suffix", default=None, help="Hậu tố nhận diện phần cứng, dạng hw<tên> (vd. hw3090).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    arch = args.arch or cfg.model.arch
    seed = args.seed if args.seed is not None else cfg.train.seed
    lr = args.lr if args.lr is not None else cfg.train.learning_rate
    max_length = args.max_length or cfg.preprocess.max_length

    try:
        model_cfg = resolve_model(cfg, args.model)
    except ValueError as exc:
        logger.error(str(exc))
        sys.exit(1)

    use_subset = args.undersample_ratio is not None or args.minority_fraction is not None
    if use_subset and arch == "multitask":
        logger.error("--undersample_ratio/--minority_fraction chỉ dùng cho đơn nhiệm (--arch sentiment|topic).")
        sys.exit(1)
    if args.undersample_ratio is not None and args.minority_fraction is not None:
        logger.error("Chỉ chọn MỘT trong --undersample_ratio / --minority_fraction.")
        sys.exit(1)
    if args.run_suffix is not None and not __import__("re").fullmatch(r"hw[a-z0-9]+", args.run_suffix):
        logger.error("--run_suffix phải có dạng hw<chữ thường/số>, vd. hw3090.")
        sys.exit(1)
    if args.focal_gamma is not None:
        cfg.loss.focal_gamma = float(args.focal_gamma)
    if args.cb_beta is not None:
        cfg.loss.cb_beta = float(args.cb_beta)

    # Tập con train (tính sẵn ở đây để ghi phân bố vào config.yaml và config_hash).
    subset_idx, extra = None, {}
    if use_subset:
        root0 = project_root()
        tr = load_tokenized(processed_path(root0 / cfg.paths.processed_dir, args.model, "train", max_length))
        base_idx = np.arange(tr["input_ids"].shape[0])
        if args.debug:
            tr, base_idx = subsample_tensors(tr, DEBUG_N_TRAIN, seed)
        label_key = "sentiment_label" if arch == "sentiment" else "topic_label"
        names = list(cfg.labels[arch])
        local_idx, counts = make_train_subset(tr[label_key].numpy(), arch, len(names), args.undersample_ratio,
                                              args.minority_fraction, args.data_seed)
        subset_idx = (local_idx, base_idx[local_idx])
        extra["train_subset"] = {
            "task": arch, "undersample_ratio": args.undersample_ratio, "minority_fraction": args.minority_fraction,
            "data_seed": args.data_seed, "counts": {names[c]: n for c, n in counts.items()}, "n_train_subset": int(len(local_idx)),
        }
    if args.run_suffix:
        extra["run_suffix"] = args.run_suffix

    suffixes = build_suffixes(args.focal_gamma, args.cb_beta, args.undersample_ratio, args.minority_fraction, args.run_suffix)
    run_name = args.experiment_name or build_run_name(
        arch, args.model, args.loss, seed, lr if args.lr is not None else None, suffixes
    )

    root = project_root()
    runs_root = (root / "runs" / "_debug") if args.debug else (root / "runs")
    ckpt_root = (root / "checkpoints" / "_debug") if args.debug else (root / "checkpoints")
    run_dir = runs_root / run_name
    ckpt_dir = ckpt_root / run_name

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "run=%s | device=%s | arch=%s | model=%s | loss=%s | seed=%d | lr=%s | debug=%s",
        run_name, device, arch, args.model, args.loss, seed, lr, args.debug,
    )

    # --- Cấu hình đầy đủ sau khi gộp + config_hash (mục 12.2, 6.1). ---
    # QUAN TRỌNG: run_name phải nằm trong dict TRƯỚC khi tính hash (giữ đúng thứ tự như
    # run_all.py tính, để hai nơi luôn ra cùng config_hash cho cùng một run).
    run_config = {"run_name": run_name, **build_run_config(cfg, arch, args.model, model_cfg, args.loss, seed, lr, max_length, args.debug, extra=extra)}
    config_hash = compute_config_hash(run_config)
    run_config["config_hash"] = config_hash

    # --- Bỏ qua / báo lỗi cần --force / xoá sạch rồi chạy lại. ---
    status_path = run_dir / "STATUS"
    config_path = run_dir / "config.yaml"
    metrics_test_path = run_dir / "metrics_test.json"

    if args.force:
        if run_dir.exists() or ckpt_dir.exists():
            logger.warning("--force: xoá thư mục run cũ '%s' và '%s' rồi chạy lại từ đầu.", run_dir, ckpt_dir)
            shutil.rmtree(run_dir, ignore_errors=True)
            shutil.rmtree(ckpt_dir, ignore_errors=True)
    elif config_path.exists():
        try:
            existing_hash = yaml.safe_load(config_path.read_text(encoding="utf-8")).get("config_hash")
        except Exception:
            existing_hash = None
        is_finished = status_path.exists() and status_path.read_text(encoding="utf-8").strip() == "finished"
        if is_finished and metrics_test_path.exists():
            if existing_hash == config_hash:
                logger.info("Run '%s' đã chạy xong với cùng cấu hình (config_hash=%s), bỏ qua.", run_name, config_hash)
                return
            logger.error(
                "Run '%s' đã tồn tại với cấu hình KHÁC (cũ=%s, mới=%s). Dùng --force để xoá và chạy lại.",
                run_name, existing_hash, config_hash,
            )
            sys.exit(1)

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    status_path.write_text("running", encoding="utf-8")
    config_path.write_text(yaml.safe_dump(run_config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    attach_run_file_handler(run_dir / "train.log")
    start_time = time.time()

    try:
        _run_training(args, cfg, arch, model_cfg, run_dir, ckpt_dir, seed, lr, max_length, config_hash, device, subset_idx)
        status_path.write_text("finished", encoding="utf-8")
    except Exception:
        status_path.write_text("failed", encoding="utf-8")
        logger.exception("Run '%s' LỖI, xem traceback phía trên.", run_name)
        raise
    finally:
        end_time = time.time()
        code_hash = compute_code_hash(root)
        env_info = gather_env_info(code_hash, start_time, end_time)
        (run_dir / "env.json").write_text(json.dumps(env_info, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_training(args, cfg, arch, model_cfg, run_dir, ckpt_dir, seed, lr, max_length, config_hash, device, subset_idx=None):
    root = project_root()
    processed_dir = root / cfg.paths.processed_dir
    interim_dir = root / cfg.paths.interim_dir

    train_path = processed_path(processed_dir, args.model, "train", max_length)
    dev_path = processed_path(processed_dir, args.model, "dev", max_length)
    test_path = processed_path(processed_dir, args.model, "test", max_length)
    for p in (train_path, dev_path, test_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Thiếu {p}. Hãy chạy scripts/02_tokenize.py --model {args.model} --max_length {max_length} trước."
            )

    train_tensors = load_tokenized(train_path)
    dev_tensors = load_tokenized(dev_path)
    test_tensors = load_tokenized(test_path)

    dev_sentences = pd.read_parquet(interim_dir / "dev.parquet")["sentence"].tolist()
    test_sentences = pd.read_parquet(interim_dir / "test.parquet")["sentence"].tolist()
    dev_idx = list(range(len(dev_sentences)))
    test_idx = list(range(len(test_sentences)))

    if args.debug:
        train_tensors, _ = subsample_tensors(train_tensors, DEBUG_N_TRAIN, seed)
        dev_tensors, dev_idx_arr = subsample_tensors(dev_tensors, DEBUG_N_DEV, seed)
        test_tensors, test_idx_arr = subsample_tensors(test_tensors, DEBUG_N_TEST, seed)
        dev_idx, test_idx = dev_idx_arr.tolist(), test_idx_arr.tolist()
        dev_sentences = [dev_sentences[i] for i in dev_idx]
        test_sentences = [test_sentences[i] for i in test_idx]
        cfg.train.num_epochs = 1
        logger.info(
            "Chế độ --debug: train=%d, dev=%d, test=%d câu, 1 epoch.",
            train_tensors["input_ids"].shape[0], dev_tensors["input_ids"].shape[0], test_tensors["input_ids"].shape[0],
        )

    if subset_idx is not None:
        local_idx, orig_idx = subset_idx
        train_tensors = {k: v[torch.as_tensor(local_idx)] for k, v in train_tensors.items()}
        (run_dir / "train_subset_idx.json").write_text(
            json.dumps({"train_idx": [int(i) for i in orig_idx], "data_seed": args.data_seed,
                        "undersample_ratio": args.undersample_ratio, "minority_fraction": args.minority_fraction},
                       ensure_ascii=False), encoding="utf-8")
        label_key = "sentiment_label" if arch == "sentiment" else "topic_label"
        names = list(cfg.labels[arch])
        dist = {names[c]: int((train_tensors[label_key] == c).sum()) for c in range(len(names))}
        logger.info("Tập con train (data_seed=%d, undersample_ratio=%s, minority_fraction=%s): %d câu, phân bố %s",
                    args.data_seed, args.undersample_ratio, args.minority_fraction, len(local_idx), dist)

    train_ds = VSFCTensorDataset(train_tensors)
    dev_ds = VSFCTensorDataset(dev_tensors)
    test_ds = VSFCTensorDataset(test_tensors)
    logger.info("train=%d mẫu, dev=%d mẫu, test=%d mẫu", len(train_ds), len(dev_ds), len(test_ds))

    logger.info("Khởi tạo model từ trọng số gốc trên Hugging Face: %s (không phải từ checkpoint run khác).", model_cfg["pretrained_name"])
    model = build_model(arch, model_cfg, cfg)

    trainer = Trainer(model, arch, args.loss, run_dir, ckpt_dir, cfg, device, seed, config_hash, learning_rate=lr)
    trainer.fit(train_ds, dev_ds)

    # --- Tự động đánh giá checkpoint tốt nhất trên dev và test (thay cho chạy 05_evaluate.py riêng). ---
    best_path = ckpt_dir / "best.safetensors"
    if not best_path.exists():
        raise RuntimeError(f"Không tìm thấy {best_path} sau khi train.")
    best_meta = json.loads((ckpt_dir / "best_meta.json").read_text(encoding="utf-8"))
    model = load_safetensors_for_inference(model, best_path, device)
    logger.info("Đã nạp best.safetensors (epoch=%d, dev_score=%.4f) để đánh giá.", best_meta["epoch"], best_meta["dev_score"])

    dev_loader = DataLoader(dev_ds, batch_size=cfg.train.eval_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.train.eval_batch_size, shuffle=False)

    dev_metrics = evaluate_and_save(
        model, arch, device, dev_loader, cfg, dev_sentences, run_dir, "dev",
        extra_meta={"best_epoch": best_meta["epoch"]}, idx=dev_idx,
    )
    test_metrics = evaluate_and_save(
        model, arch, device, test_loader, cfg, test_sentences, run_dir, "test",
        save_errors=True, save_confusion=True, extra_meta={"best_epoch": best_meta["epoch"]}, idx=test_idx,
    )
    for task, m in dev_metrics.items():
        logger.info("[%s] dev:  acc=%.4f f1_macro=%.4f f1_weighted=%.4f", task, m["accuracy"], m["f1_macro"], m["f1_weighted"])
    for task, m in test_metrics.items():
        logger.info("[%s] test: acc=%.4f f1_macro=%.4f f1_weighted=%.4f", task, m["accuracy"], m["f1_macro"], m["f1_weighted"])

    _cleanup_checkpoints(cfg, ckpt_dir)


def _cleanup_checkpoints(cfg, ckpt_dir: Path) -> None:
    keep = cfg.train.keep_ckpt
    last_path = ckpt_dir / "last.pt"
    best_path = ckpt_dir / "best.safetensors"
    if keep == "all":
        return
    if keep in ("best", "none") and last_path.exists():
        last_path.unlink()
        logger.info("Run hoàn tất: đã xoá %s (keep_ckpt=%s).", last_path, keep)
    if keep == "none" and best_path.exists():
        best_path.unlink()
        logger.info("Run hoàn tất: đã xoá %s (keep_ckpt=none).", best_path)


if __name__ == "__main__":
    main()
