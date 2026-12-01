"""Kiểm tra tokenizer SentencePiece gốc cho `visobert-spm` (mục A3 yêu cầu bổ
sung, không nằm trong readme_v1.md gốc) - xác nhận cách tokenize mới ĐÚNG và
TỐT HƠN cách cũ (transformers tự chuyển đổi sai, xem docs/PROGRESS.md), trước
khi cho phép chạy huấn luyện thật.

KHÔNG train. Dừng (exit 1) nếu bất kỳ mục kiểm tra nào KHÔNG đạt.

Cách chạy:
    python scripts/10_verify_visobert_spm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from src.config import load_config, project_root, resolve_model
from src.data.tokenize_data import load_sentencepiece_processor, load_tokenized, processed_path, tokenize_dataframe_sentencepiece
from src.utils.logging_utils import get_logger

logger = get_logger("verify_visobert_spm")

SAMPLE_SEED = 12345
N_DECODE_CHECK = 20
N_MLM_SENTENCES = 300
MASK_PROB = 0.15
PRETRAINED = "uitnlp/visobert"

all_ok = True


def check(label: str, ok: bool, detail: str = "") -> None:
    global all_ok
    status = "OK" if ok else "LỖI"
    logger.info("[%s] %s%s", status, label, f" - {detail}" if detail else "")
    if not ok:
        all_ok = False


def main():
    root = project_root()
    cfg = load_config(root / "config" / "default.yaml")
    model_cfg = resolve_model(cfg, "visobert-spm")
    max_length = cfg.preprocess.max_length
    interim_dir = root / cfg.paths.interim_dir
    processed_dir = root / cfg.paths.processed_dir

    hf_tok = AutoTokenizer.from_pretrained(PRETRAINED)
    sp = load_sentencepiece_processor(PRETRAINED)
    logger.info("Đã nạp HF tokenizer + SentencePieceProcessor gốc (%d mảnh) cho %s.", sp.get_piece_size(), PRETRAINED)

    # ------------------------------------------------------------------ #
    # (a) Với mọi mảnh trong từ vựng SentencePiece: id HF = id SentencePiece + 1,
    # trừ các token đặc biệt.
    print("\n" + "=" * 78)
    print("(a) ĐỐI CHIẾU ID: HF = SentencePiece + 1 (trừ token đặc biệt)")
    print("=" * 78)
    special_ids_hf = {hf_tok.bos_token_id, hf_tok.eos_token_id, hf_tok.pad_token_id, hf_tok.unk_token_id, hf_tok.mask_token_id}
    n_mismatch = 0
    mismatch_examples = []
    for sp_id in range(sp.get_piece_size()):
        piece = sp.id_to_piece(sp_id)
        hf_id = hf_tok.convert_tokens_to_ids(piece)
        if hf_id in special_ids_hf or piece in hf_tok.all_special_tokens:
            continue
        if hf_id != sp_id + 1:
            n_mismatch += 1
            if len(mismatch_examples) < 10:
                mismatch_examples.append((sp_id, piece, hf_id))
    print(f"  Số mảnh KHÔNG khớp quy luật HF=SP+1 (loại token đặc biệt): {n_mismatch}/{sp.get_piece_size()}")
    if mismatch_examples:
        print(f"  Ví dụ lệch: {mismatch_examples}")
    check("(a) Mọi mảnh (trừ đặc biệt) có HF_id = SP_id + 1", n_mismatch == 0, f"{n_mismatch} mảnh lệch")

    # ------------------------------------------------------------------ #
    # (b) 'giảng viên' -> ['▁giảng','▁viên']; token TB/câu ~14,5; <unk>=0%; giải mã ngược.
    print("\n" + "=" * 78)
    print("(b) KIỂM TRA TOKENIZE + GIẢI MÃ NGƯỢC")
    print("=" * 78)
    probe = sp.encode("giảng viên", out_type=str)
    print(f"  'giảng viên' -> {probe}")
    check("(b.1) 'giảng viên' -> ['▁giảng','▁viên']", probe == ["▁giảng", "▁viên"], str(probe))

    train_df = pd.read_parquet(interim_dir / "train.parquet")
    texts = train_df["norm_sentence"].fillna("").tolist()
    lengths = [len(sp.encode(t, out_type=str)) for t in texts]
    avg_len = sum(lengths) / len(lengths)
    print(f"  Token trung bình/câu (train, n={len(texts)}): {avg_len:.2f}")
    check("(b.2) Token TB/câu xấp xỉ 14,5 (sai số <= 0,5)", abs(avg_len - 14.5) <= 0.5, f"{avg_len:.2f}")

    train_cache_path = processed_path(processed_dir, "visobert-spm", "train", max_length)
    if not train_cache_path.exists():
        logger.error("Chưa có cache %s - hãy chạy scripts/02_tokenize.py --model visobert-spm trước.", train_cache_path)
        sys.exit(1)
    train_tensors = load_tokenized(train_cache_path)
    input_ids = train_tensors["input_ids"]
    attn = train_tensors["attention_mask"]
    unk_id = hf_tok.unk_token_id
    n_unk = int(((input_ids == unk_id) & (attn == 1)).sum().item())
    n_real_tokens = int(attn.sum().item())
    unk_ratio = n_unk / n_real_tokens * 100 if n_real_tokens else float("nan")
    print(f"  Số token <unk> trong cache train (trong vùng attention_mask=1): {n_unk}/{n_real_tokens} ({unk_ratio:.4f}%)")
    check("(b.3) Tỷ lệ <unk> = 0%", n_unk == 0, f"{unk_ratio:.4f}%")

    rng = np.random.RandomState(SAMPLE_SEED)
    decode_idx = rng.choice(len(train_df), size=N_DECODE_CHECK, replace=False)
    n_decode_ok = 0
    print(f"\n  Giải mã ngược {N_DECODE_CHECK} câu (idx={sorted(decode_idx.tolist())}):")
    for i in sorted(decode_idx.tolist()):
        original = train_df.iloc[i]["norm_sentence"]
        ids = input_ids[i][attn[i] == 1].tolist()
        decoded = hf_tok.decode(ids, skip_special_tokens=True).strip()
        ok = decoded == original.strip()
        n_decode_ok += int(ok)
        mark = "OK" if ok else "LỆCH"
        print(f"    [{mark}] gốc='{original}' | giải mã='{decoded}'")
    check(f"(b.4) Giải mã ngược khớp câu gốc", n_decode_ok == N_DECODE_CHECK, f"{n_decode_ok}/{N_DECODE_CHECK} khớp")

    # ------------------------------------------------------------------ #
    # (c) MLM loss: 300 câu dev, che 15% token (seed cố định), so cách cũ (lỗi) vs mới.
    print("\n" + "=" * 78)
    print("(c) SO SÁNH LOSS MLM: CÁCH TOKENIZE CŨ (LỖI) vs MỚI (SentencePiece gốc)")
    print("=" * 78)
    dev_df = pd.read_parquet(interim_dir / "dev.parquet")
    rng2 = np.random.RandomState(SAMPLE_SEED)
    sample_idx = rng2.choice(len(dev_df), size=min(N_MLM_SENTENCES, len(dev_df)), replace=False)
    dev_sample = dev_df.iloc[sorted(sample_idx.tolist())].reset_index(drop=True)
    logger.info("Đã chọn %d câu dev (seed=%d) để kiểm MLM.", len(dev_sample), SAMPLE_SEED)

    logger.info("Đang nạp AutoModelForMaskedLM('%s')... (chỉ forward, không train)", PRETRAINED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlm_model = AutoModelForMaskedLM.from_pretrained(PRETRAINED).to(device)
    mlm_model.eval()

    special_ids = {hf_tok.bos_token_id, hf_tok.eos_token_id, hf_tok.pad_token_id}
    mask_id = hf_tok.mask_token_id

    def masked_mlm_loss(input_ids_t: torch.Tensor, attn_t: torch.Tensor, seed_base: int) -> tuple[float, int]:
        ids = input_ids_t.clone()
        labels = torch.full_like(ids, -100)
        for row in range(ids.shape[0]):
            candidates = [j for j in range(ids.shape[1]) if attn_t[row, j].item() == 1 and ids[row, j].item() not in special_ids]
            if not candidates:
                continue
            r = np.random.RandomState(seed_base + row)
            n_mask = max(1, int(round(len(candidates) * MASK_PROB)))
            n_mask = min(n_mask, len(candidates))
            chosen = r.choice(candidates, size=n_mask, replace=False)
            for j in chosen:
                labels[row, j] = ids[row, j]
                ids[row, j] = mask_id
        with torch.no_grad():
            out = mlm_model(input_ids=ids.to(device), attention_mask=attn_t.to(device), labels=labels.to(device))
        n_masked = int((labels != -100).sum().item())
        return float(out.loss.item()), n_masked

    # Cách CŨ (lỗi): tokenize bằng AutoTokenizer.__call__ trực tiếp (transformers tự chuyển đổi).
    old_encoded = hf_tok(
        dev_sample["norm_sentence"].tolist(), padding="max_length", truncation=True,
        max_length=max_length, return_tensors="pt",
    )
    old_loss, old_n_masked = masked_mlm_loss(old_encoded["input_ids"], old_encoded["attention_mask"], seed_base=SAMPLE_SEED)

    # Cách MỚI: SentencePieceProcessor gốc (tokenize_dataframe_sentencepiece).
    dev_sample_for_tok = dev_sample.rename(columns={}).copy()
    new_tensors = tokenize_dataframe_sentencepiece(dev_sample_for_tok, sp, hf_tok, max_length, text_col="norm_sentence")
    new_loss, new_n_masked = masked_mlm_loss(new_tensors["input_ids"], new_tensors["attention_mask"], seed_base=SAMPLE_SEED)

    print(f"  Cách CŨ (lỗi, transformers tự chuyển đổi): loss MLM = {old_loss:.4f} (trên {old_n_masked} token bị che)")
    print(f"  Cách MỚI (SentencePiece gốc):               loss MLM = {new_loss:.4f} (trên {new_n_masked} token bị che)")
    print(f"  Chênh lệch: {old_loss - new_loss:+.4f} (cách mới thấp hơn {(old_loss - new_loss) / old_loss * 100:.1f}%)" if old_loss > new_loss else "  CẢNH BÁO: cách mới KHÔNG thấp hơn cách cũ.")
    check("(c) Loss MLM cách MỚI thấp hơn RÕ RỆT cách CŨ", new_loss < old_loss * 0.95, f"cũ={old_loss:.4f}, mới={new_loss:.4f}")

    print("\n" + "=" * 78)
    if all_ok:
        print("TẤT CẢ KIỂM TRA (a)(b)(c) ĐỀU ĐẠT.")
    else:
        print("CÓ KIỂM TRA KHÔNG ĐẠT - XEM CHI TIẾT Ở TRÊN.")
    print("=" * 78)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
