"""Huấn luyện PhoBERT-v2/ViSoBERT/XLM-R (multitask hoặc single-task) với
checkpoint/resume, chọn --loss, early stopping theo dev (readme_v1.md Bước 3).

Checkpoint (mục 7): checkpoints/<run_name>/
    last.pt           - model/optimizer/scheduler/scaler/epoch/RNG/best_metric/
                         patience_counter/config_hash (để resume)
    best.safetensors  - chỉ trọng số, fp16
    best_meta.json    - epoch, dev score, config_hash của checkpoint tốt nhất

Log (mục 6.1): runs/<run_name>/
    train.log, history.jsonl, STATUS (gắn ở script gọi, không phải ở đây)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.training.losses import (
    build_loss_fn,
    build_weighted_sampler,
    class_counts_from_labels,
    compute_class_weights,
    oversample_sampler_weights,
)
from src.training.metrics import compute_classification_metrics, summarize_for_log
from src.utils.logging_utils import get_logger
from src.utils.seed import get_rng_state, make_generator, seed_worker, set_rng_state

logger = get_logger(__name__)


class ConfigMismatchError(RuntimeError):
    pass


class Trainer:
    def __init__(
        self,
        model,
        arch: str,
        loss_name: str,
        run_dir: str | Path,
        ckpt_dir: str | Path,
        cfg,
        device: torch.device,
        seed: int,
        config_hash: str,
        learning_rate: float | None = None,
    ):
        self.model = model.to(device)
        self.arch = arch  # "multitask" | "sentiment" | "topic"
        self.loss_name = loss_name
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.device = device
        self.seed = seed
        self.config_hash = config_hash
        self.learning_rate = learning_rate if learning_rate is not None else cfg.train.learning_rate
        self.use_amp = bool(cfg.train.fp16) and device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.loss_fn_sentiment = None
        self.loss_fn_topic = None
        self.loss_fn = None
        self.sampler_weights = None

    # ------------------------------------------------------------------ #
    def _setup_loss_and_sampler(self, train_ds) -> None:
        cfg = self.cfg
        sentiment_labels = train_ds.tensors["sentiment_label"]
        topic_labels = train_ds.tensors["topic_label"]
        n_sent, n_topic = cfg.model.num_sentiment_labels, cfg.model.num_topic_labels
        sentiment_names, topic_names = cfg.labels.sentiment, cfg.labels.topic

        if self.arch in ("multitask", "sentiment"):
            counts = class_counts_from_labels(sentiment_labels, n_sent)
            logger.info("[sentiment] Số lượng nhãn trên TRAIN: %s", dict(zip(sentiment_names, counts.tolist())))
            w = compute_class_weights(self.loss_name, counts, cfg.loss.cb_beta)
            if w is not None:
                logger.info(
                    "[sentiment] Trọng số lớp (--loss=%s): %s",
                    self.loss_name, dict(zip(sentiment_names, [round(x, 4) for x in w.tolist()])),
                )
                w = w.to(self.device)
            self.loss_fn_sentiment = build_loss_fn(self.loss_name, w, cfg.loss.focal_gamma)

        if self.arch in ("multitask", "topic"):
            counts = class_counts_from_labels(topic_labels, n_topic)
            logger.info("[topic] Số lượng nhãn trên TRAIN: %s", dict(zip(topic_names, counts.tolist())))
            w = compute_class_weights(self.loss_name, counts, cfg.loss.cb_beta)
            if w is not None:
                logger.info(
                    "[topic] Trọng số lớp (--loss=%s): %s",
                    self.loss_name, dict(zip(topic_names, [round(x, 4) for x in w.tolist()])),
                )
                w = w.to(self.device)
            self.loss_fn_topic = build_loss_fn(self.loss_name, w, cfg.loss.focal_gamma)

        if self.arch != "multitask":
            self.loss_fn = self.loss_fn_sentiment if self.arch == "sentiment" else self.loss_fn_topic

        if self.loss_name == "oversample":
            self.sampler_weights = oversample_sampler_weights(
                self.arch, sentiment_labels, topic_labels, n_sent, n_topic
            )

    def _build_train_loader(self, train_ds) -> DataLoader:
        cfg = self.cfg
        if self.sampler_weights is not None:
            sampler = build_weighted_sampler(self.sampler_weights, make_generator(self.seed))
            return DataLoader(
                train_ds, batch_size=cfg.train.batch_size, sampler=sampler,
                num_workers=cfg.train.num_workers, worker_init_fn=seed_worker,
            )
        return DataLoader(
            train_ds, batch_size=cfg.train.batch_size, shuffle=True,
            num_workers=cfg.train.num_workers, worker_init_fn=seed_worker, generator=make_generator(self.seed),
        )

    # ------------------------------------------------------------------ #
    def fit(self, train_ds, dev_ds) -> dict:
        """Trả về dev_metrics của checkpoint tốt nhất (để caller log/đối chiếu)."""
        cfg = self.cfg
        self._setup_loss_and_sampler(train_ds)
        train_loader = self._build_train_loader(train_ds)
        dev_loader = DataLoader(
            dev_ds, batch_size=cfg.train.eval_batch_size, shuffle=False, num_workers=cfg.train.num_workers
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=cfg.train.weight_decay
        )
        total_steps = len(train_loader) * cfg.train.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * cfg.train.warmup_ratio),
            num_training_steps=total_steps,
        )

        start_epoch, best_metric, patience_counter, best_dev_metrics = self._maybe_resume(optimizer, scheduler)

        if start_epoch >= cfg.train.num_epochs:
            logger.info("Đã huấn luyện đủ %d epoch trước đó, bỏ qua training.", cfg.train.num_epochs)
            return best_dev_metrics or self.evaluate(dev_loader)

        for epoch in range(start_epoch, cfg.train.num_epochs):
            t0 = time.time()
            train_loss, train_loss_sent, train_loss_topic, label_dist = self._train_one_epoch(
                train_loader, optimizer, scheduler
            )
            if self.loss_name == "oversample":
                logger.info("[epoch %d] Phân bố nhãn thực tế đã lấy mẫu (oversample): %s", epoch + 1, label_dist)

            dev_metrics = self.evaluate(dev_loader)
            dev_score = self._primary_metric(dev_metrics)

            improved = dev_score > best_metric
            if improved:
                best_metric = dev_score
                patience_counter = 0
                best_dev_metrics = dev_metrics
                self._save_best(epoch, best_metric)
            else:
                patience_counter += 1

            self._save_checkpoint(
                self.ckpt_dir / "last.pt", epoch, optimizer, scheduler, best_metric, patience_counter
            )
            current_lr = scheduler.get_last_lr()[0]
            self._log_history(epoch, train_loss, train_loss_sent, train_loss_topic, dev_metrics, current_lr, time.time() - t0)

            logger.info(
                "Epoch %d/%d | train_loss=%.4f | dev: %s | best=%.4f | patience=%d/%d",
                epoch + 1, cfg.train.num_epochs, train_loss,
                self._format_dev(dev_metrics), best_metric, patience_counter, cfg.train.patience,
            )

            if patience_counter >= cfg.train.patience:
                logger.info("Early stopping tại epoch %d (không cải thiện %d epoch liên tiếp).", epoch + 1, patience_counter)
                break

        return best_dev_metrics

    # ------------------------------------------------------------------ #
    def _train_one_epoch(self, loader, optimizer, scheduler):
        self.model.train()
        total_loss, total_sent, total_topic, n_batches = 0.0, 0.0, 0.0, 0
        label_counts = {"sentiment": {}, "topic": {}}

        for batch in loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                loss, loss_sent, loss_topic = self._compute_batch_loss(batch)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.max_grad_norm)
            self.scaler.step(optimizer)
            self.scaler.update()
            scheduler.step()

            total_loss += loss.item()
            if loss_sent is not None:
                total_sent += loss_sent.item()
            if loss_topic is not None:
                total_topic += loss_topic.item()
            n_batches += 1

            if self.loss_name == "oversample":
                if "sentiment_label" in batch:
                    for v in batch["sentiment_label"].cpu().tolist():
                        label_counts["sentiment"][v] = label_counts["sentiment"].get(v, 0) + 1
                if "topic_label" in batch:
                    for v in batch["topic_label"].cpu().tolist():
                        label_counts["topic"][v] = label_counts["topic"].get(v, 0) + 1

        n = max(n_batches, 1)
        avg_sent = total_sent / n if self.arch == "multitask" else None
        avg_topic = total_topic / n if self.arch == "multitask" else None
        return total_loss / n, avg_sent, avg_topic, label_counts

    def _compute_batch_loss(self, batch):
        if self.arch == "multitask":
            sentiment_logits, topic_logits = self.model(batch["input_ids"], batch["attention_mask"])
            loss_sent = self.loss_fn_sentiment(sentiment_logits, batch["sentiment_label"])
            loss_topic = self.loss_fn_topic(topic_logits, batch["topic_label"])
            return loss_sent + loss_topic, loss_sent, loss_topic
        label_key = "sentiment_label" if self.arch == "sentiment" else "topic_label"
        logits = self.model(batch["input_ids"], batch["attention_mask"])
        loss = self.loss_fn(logits, batch[label_key])
        return loss, None, None

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def evaluate(self, loader) -> dict:
        self.model.eval()
        label_cfg = self.cfg.labels
        if self.arch == "multitask":
            y_true = {"sentiment": [], "topic": []}
            y_pred = {"sentiment": [], "topic": []}
        else:
            y_true, y_pred = [], []

        for batch in loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            if self.arch == "multitask":
                sentiment_logits, topic_logits = self.model(batch["input_ids"], batch["attention_mask"])
                y_true["sentiment"].extend(batch["sentiment_label"].cpu().tolist())
                y_pred["sentiment"].extend(sentiment_logits.argmax(dim=-1).cpu().tolist())
                y_true["topic"].extend(batch["topic_label"].cpu().tolist())
                y_pred["topic"].extend(topic_logits.argmax(dim=-1).cpu().tolist())
            else:
                label_key = "sentiment_label" if self.arch == "sentiment" else "topic_label"
                logits = self.model(batch["input_ids"], batch["attention_mask"])
                y_true.extend(batch[label_key].cpu().tolist())
                y_pred.extend(logits.argmax(dim=-1).cpu().tolist())

        if self.arch == "multitask":
            return {
                "sentiment": compute_classification_metrics(y_true["sentiment"], y_pred["sentiment"], label_cfg.sentiment),
                "topic": compute_classification_metrics(y_true["topic"], y_pred["topic"], label_cfg.topic),
            }
        names = label_cfg.sentiment if self.arch == "sentiment" else label_cfg.topic
        return {self.arch: compute_classification_metrics(y_true, y_pred, names)}

    # ------------------------------------------------------------------ #
    @staticmethod
    def _primary_metric(dev_metrics: dict) -> float:
        scores = [m["f1_macro"] for m in dev_metrics.values()]
        return sum(scores) / len(scores)

    @staticmethod
    def _format_dev(dev_metrics: dict) -> str:
        return " | ".join(f"{task}: {summarize_for_log(m)}" for task, m in dev_metrics.items())

    def _save_checkpoint(self, path, epoch, optimizer, scheduler, best_metric, patience_counter=0):
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state": self.model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": self.scaler.state_dict() if self.use_amp else None,
                "rng_state": get_rng_state(),
                "best_metric": best_metric,
                "patience_counter": patience_counter,
                "arch": self.arch,
                "config_hash": self.config_hash,
            },
            path,
        )

    def _save_best(self, epoch: int, best_metric: float) -> None:
        state = {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in self.model.state_dict().items()}
        save_file(state, str(self.ckpt_dir / "best.safetensors"))
        meta = {"epoch": epoch + 1, "dev_score": best_metric, "config_hash": self.config_hash}
        (self.ckpt_dir / "best_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def _maybe_resume(self, optimizer, scheduler):
        last_path = self.ckpt_dir / "last.pt"
        if not (self.cfg.train.resume and last_path.exists()):
            return 0, float("-inf"), 0, None
        # map_location="cpu": rng_state là ByteTensor CPU-only (torch.set_rng_state chỉ
        # nhận tensor trên CPU); model/optimizer.load_state_dict tự chuyển tensor sang
        # đúng device của param khi gán, nên không cần map_location=self.device ở đây.
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        ckpt_hash = ckpt.get("config_hash")
        if ckpt_hash is not None and ckpt_hash != self.config_hash:
            raise ConfigMismatchError(
                f"last.pt tại '{last_path}' có config_hash='{ckpt_hash}' khác cấu hình hiện tại "
                f"'{self.config_hash}'. Cấu hình (gamma/beta/lr/max_length/...) đã bị đổi giữa chừng. "
                f"Dùng --force để xoá thư mục run này và chạy lại từ đầu."
            )
        logger.info("Tìm thấy checkpoint tại %s, đang resume từ epoch %d...", last_path, ckpt["epoch"])
        self.model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if self.use_amp and ckpt.get("scaler_state") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state"])
        if ckpt.get("rng_state") is not None:
            set_rng_state(ckpt["rng_state"])
        return ckpt["epoch"], ckpt["best_metric"], ckpt.get("patience_counter", 0), None

    def _log_history(self, epoch, train_loss, train_loss_sent, train_loss_topic, dev_metrics, lr, elapsed):
        record: dict = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "lr": lr,
            "epoch_time_sec": round(elapsed, 1),
        }
        if train_loss_sent is not None:
            record["train_loss_sent"] = train_loss_sent
        if train_loss_topic is not None:
            record["train_loss_topic"] = train_loss_topic
        for task, m in dev_metrics.items():
            record[f"dev_acc_{task}"] = m["accuracy"]
            record[f"dev_macro_f1_{task}"] = m["f1_macro"]
            label_names = self.cfg.labels[task]
            for cname in label_names:
                record[f"dev_f1_{task}_{cname}"] = m["per_class_report"][cname]["f1-score"]
        with open(self.run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_checkpoint_for_inference(model, checkpoint_path: str | Path, device: torch.device):
    """Giữ nguyên cho code cũ (checkpoints/models/.../best.pt hoặc last.pt, định dạng torch.save cũ)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


def load_safetensors_for_inference(model, safetensors_path: str | Path, device: torch.device):
    """Nạp best.safetensors (fp16, chỉ trọng số) của run kiểu mới (mục 7)."""
    from safetensors.torch import load_file

    state = load_file(str(safetensors_path))
    state = {k: v.to(torch.float32) for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
