"""R0.3 (REVISION_PLAN): kiểm tra tái lập INFERENCE trên máy mới.

Nạp `checkpoints/<run>/best.safetensors` CŨ (không train), dự đoán lại dev và test
bằng đúng đường suy luận của 04_train_model.py (build_model -> load_safetensors_for_inference
-> src.evaluation.evaluate.run_inference, fp32, eval_batch_size), rồi so với
`runs/<run>/predictions_{dev,test}.csv` cũ: số câu dự đoán khác, chênh logit lớn nhất,
Δ macro-F1. KHÔNG ghi gì vào runs/ hay checkpoints/.

Đầu ra: paper_assets/revision/R0_reeval.csv (+ R0_reeval_env.json)
Ngưỡng: khác 0 câu, hoặc <= 0,1% số câu (do fp16) -> PASS; ngược lại FAIL (exit 2).

Cách chạy:
    python scripts/11_reeval_checkpoint.py
    python scripts/11_reeval_checkpoint.py --runs multitask__phobert-v2__ce__s42
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.config import load_config, project_root, resolve_model
from src.data.tokenize_data import load_tokenized, processed_path
from src.data.torch_dataset import VSFCTensorDataset
from src.evaluation.evaluate import run_inference
from src.training.trainer import load_safetensors_for_inference

DEFAULT_RUNS = ["multitask__phobert-v2__ce__s42", "multitask__xlmr__ce__s42", "multitask__visobert-spm__ce__s42"]
THRESHOLD = 0.001  # 0,1%


def _build_model_fn(root: Path):
    spec = importlib.util.spec_from_file_location("train_model_mod", root / "scripts" / "04_train_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    root = project_root()
    cfg = load_config(root / args.config)
    build_model = _build_model_fn(root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = root / "paper_assets" / "revision"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run_name in args.runs:
        run_dir = root / "runs" / run_name
        rcfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        arch, model_name = rcfg["arch"], rcfg["model_name"]
        model_cfg = resolve_model(cfg, model_name)
        model = build_model(arch, model_cfg, cfg)
        model = load_safetensors_for_inference(model, root / "checkpoints" / run_name / "best.safetensors", device)
        for split in ("dev", "test"):
            tensors = load_tokenized(processed_path(root / cfg.paths.processed_dir, model_name, split, rcfg["max_length"]))
            loader = DataLoader(VSFCTensorDataset(tensors), batch_size=cfg.train.eval_batch_size, shuffle=False)
            res = run_inference(model, arch, loader, device)
            old = pd.read_csv(run_dir / f"predictions_{split}.csv", encoding="utf-8-sig")
            for task, r in res.items():
                k = len(rcfg["labels"][task])
                new_pred = np.asarray(r["y_pred"]); new_logits = r["logits"]
                old_pred = old[f"pred_{task}"].to_numpy(); y = old[f"true_{task}"].to_numpy()
                old_logits = old[[f"logit_{task}_{c}" for c in range(k)]].to_numpy()
                assert (np.asarray(r["y_true"]) == y).all(), f"{run_name}/{split}/{task}: nhãn đúng không khớp thứ tự cũ"
                n_diff = int((new_pred != old_pred).sum())
                f_old = f1_score(y, old_pred, average="macro", zero_division=0)
                f_new = f1_score(y, new_pred, average="macro", zero_division=0)
                row = {"run_name": run_name, "split": split, "task": task, "n": len(y), "n_pred_diff": n_diff,
                       "pct_pred_diff": 100.0 * n_diff / len(y), "max_abs_logit_diff": float(np.abs(new_logits - old_logits).max()),
                       "mean_abs_logit_diff": float(np.abs(new_logits - old_logits).mean()),
                       "macro_f1_old": f_old * 100, "macro_f1_new": f_new * 100, "delta_macro_f1": (f_new - f_old) * 100,
                       "pass": n_diff / len(y) <= THRESHOLD}
                rows.append(row)
                print(f"[{run_name}] {split}/{task}: khác {n_diff}/{len(y)} câu ({row['pct_pred_diff']:.3f}%), "
                      f"max|Δlogit|={row['max_abs_logit_diff']:.2e}, Δ macro-F1={row['delta_macro_f1']:+.4f}")
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "R0_reeval.csv", index=False, encoding="utf-8-sig")
    import transformers
    env = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "torch": torch.__version__,
           "transformers": transformers.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "threshold_pct": THRESHOLD * 100}
    (out_dir / "R0_reeval_env.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = bool(df["pass"].all())
    print(f"-> {out_dir / 'R0_reeval.csv'} | {'PASS' if ok else 'FAIL'} (ngưỡng {THRESHOLD * 100:.1f}% số câu)")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
