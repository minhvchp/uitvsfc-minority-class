"""Chẩn đoán tokenizer ViSoBERT vs XLM-R trên tập TRAIN (KHÔNG train, chỉ đọc/thống
kê) - phục vụ giải thích vì sao ViSoBERT (Giai đoạn 2) cho kết quả yếu hơn hẳn 2 mô
hình còn lại (xem paper_assets/tables/T5_phase2.md).

Với mỗi mô hình (ViSoBERT, XLM-R): dùng ĐÚNG cột văn bản mà 04_train_model.py dùng
khi huấn luyện thật (theo use_segmentation trong config/default.yaml - cả 2 model
này đều use_segmentation=false => cột norm_sentence), tokenize toàn bộ câu TRAIN,
tính tỷ lệ token <unk>, số token trung bình/câu, in 5 câu mẫu đã tokenize.

Cách chạy:
    python scripts/09_diagnose_tokenizers.py
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from transformers import AutoTokenizer

from src.config import load_config, project_root
from src.utils.logging_utils import get_logger

logger = get_logger("diagnose_tokenizers")

N_SAMPLES = 5
SAMPLE_SEED = 12345
PROBE_WORD = "giảng viên"
MAIN_MODEL_PRETRAINED = "vinai/phobert-base-v2"


def diagnose(model_name: str, pretrained_name: str, texts: list[str]) -> dict:
    logger.info("Đang nạp tokenizer %s (%s)...", model_name, pretrained_name)
    tok = AutoTokenizer.from_pretrained(pretrained_name)
    unk = tok.unk_token
    unk_id = tok.unk_token_id

    n_tokens_total = 0
    n_unk_total = 0
    for text in texts:
        toks = tok.tokenize(text)
        n_tokens_total += len(toks)
        n_unk_total += sum(1 for t in toks if t == unk)

    avg_tokens_per_sentence = n_tokens_total / len(texts) if texts else float("nan")
    unk_ratio = n_unk_total / n_tokens_total if n_tokens_total else float("nan")

    return {
        "model": model_name,
        "pretrained_name": pretrained_name,
        "unk_token": unk,
        "unk_token_id": unk_id,
        "n_sentences": len(texts),
        "n_tokens_total": n_tokens_total,
        "n_unk_total": n_unk_total,
        "unk_ratio_pct": unk_ratio * 100,
        "avg_tokens_per_sentence": avg_tokens_per_sentence,
        "tokenizer": tok,
    }


def nfc_nfd_change_stats(texts: list[str]) -> dict:
    """Đếm có bao nhiêu câu trong `texts` thay đổi khi chuẩn hoá Unicode về NFC,
    và bao nhiêu câu thay đổi khi chuẩn hoá về NFD (so với chính câu gốc hiện có
    trong norm_sentence - không giả định trước nó đang ở dạng nào)."""
    n_nfc_changed = 0
    n_nfd_changed = 0
    nfc_examples, nfd_examples = [], []
    for t in texts:
        nfc = unicodedata.normalize("NFC", t)
        nfd = unicodedata.normalize("NFD", t)
        if nfc != t:
            n_nfc_changed += 1
            if len(nfc_examples) < 3:
                nfc_examples.append(t)
        if nfd != t:
            n_nfd_changed += 1
            if len(nfd_examples) < 3:
                nfd_examples.append(t)
    return {
        "n_total": len(texts),
        "n_nfc_changed": n_nfc_changed,
        "n_nfd_changed": n_nfd_changed,
        "nfc_changed_examples": nfc_examples,
        "nfd_changed_examples": nfd_examples,
    }


def avg_tokens_after_normalize(tok, texts: list[str], form: str) -> float:
    total = 0
    for t in texts:
        total += len(tok.tokenize(unicodedata.normalize(form, t)))
    return total / len(texts) if texts else float("nan")


def probe_word_tokenization(tokenizers: dict[str, object], word: str) -> None:
    nfc = unicodedata.normalize("NFC", word)
    nfd = unicodedata.normalize("NFD", word)
    print(f"\nTừ mẫu: '{word}'")
    print(f"  NFC ({len(nfc)} ký tự, mã: {[hex(ord(c)) for c in nfc]})")
    print(f"  NFD ({len(nfd)} ký tự, mã: {[hex(ord(c)) for c in nfd]})")
    for name, tok in tokenizers.items():
        toks_nfc = tok.tokenize(nfc)
        toks_nfd = tok.tokenize(nfd)
        same = "GIỐNG NHAU" if toks_nfc == toks_nfd else "**KHÁC NHAU**"
        print(f"  [{name}]")
        print(f"    NFC -> {toks_nfc}")
        print(f"    NFD -> {toks_nfd}")
        print(f"    ({same})")


def load_raw_sentencepiece(repo_id: str):
    """Tải file .model SentencePiece GỐC (không qua transformers) từ HF Hub bằng
    huggingface_hub, nạp trực tiếp bằng sentencepiece.SentencePieceProcessor + đọc
    proto thô (sentencepiece_model_pb2) để biết trainer_spec.model_type thật."""
    from huggingface_hub import hf_hub_download, list_repo_files
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as spm_pb2

    files = list_repo_files(repo_id)
    model_files = [f for f in files if f.endswith(".model")]
    if not model_files:
        return {"repo_id": repo_id, "files": files, "model_file": None, "sp": None, "proto": None}

    model_file = model_files[0]
    local_path = hf_hub_download(repo_id, model_file)
    sp = spm.SentencePieceProcessor(model_file=local_path)
    proto = spm_pb2.ModelProto()
    proto.ParseFromString(Path(local_path).read_bytes())
    model_type_name = proto.trainer_spec.ModelType.Name(proto.trainer_spec.model_type)
    return {
        "repo_id": repo_id,
        "files": files,
        "model_file": model_file,
        "local_path": local_path,
        "sp": sp,
        "proto": proto,
        "model_type_name": model_type_name,
        "vocab_size": sp.get_piece_size(),
    }


def inspect_normalizer(name: str, tok) -> None:
    print(f"\n--- Bộ chuẩn hoá Unicode (normalizer) của tokenizer {name} ---")
    print(f"  is_fast: {tok.is_fast}")
    if tok.is_fast:
        try:
            normalizer = tok.backend_tokenizer.normalizer
            print(f"  backend_tokenizer.normalizer: {normalizer}")
            if normalizer is not None:
                try:
                    print(f"    chi tiết: {normalizer.__dict__}")
                except Exception:
                    pass
        except Exception as e:
            print(f"  (không đọc được backend_tokenizer.normalizer: {e})")
    else:
        print("  Tokenizer chậm (không phải fast/Rust) - không có backend_tokenizer.normalizer "
              "để kiểm tra trực tiếp; xem class tokenizer:", type(tok).__name__)


def main():
    root = project_root()
    cfg = load_config(root / "config" / "default.yaml")
    interim_dir = root / cfg.paths.interim_dir

    train_df = pd.read_parquet(interim_dir / "train.parquet")
    model_cfgs = {m["name"]: m for m in cfg.models}

    targets = ["visobert", "xlmr"]
    results = []
    for name in targets:
        mcfg = model_cfgs[name]
        text_col = "seg_sentence" if mcfg["use_segmentation"] else "norm_sentence"
        texts = train_df[text_col].tolist()
        logger.info("[%s] use_segmentation=%s -> cột văn bản '%s' (đúng như 04_train_model.py dùng khi huấn luyện).",
                     name, mcfg["use_segmentation"], text_col)
        res = diagnose(name, mcfg["pretrained_name"], texts)
        res["text_col"] = text_col
        results.append(res)

    print("\n" + "=" * 78)
    print("KẾT QUẢ CHẨN ĐOÁN TOKENIZER (tập TRAIN, n=%d câu)" % len(train_df))
    print("=" * 78)
    for res in results:
        print(f"\n--- {res['model']} ({res['pretrained_name']}) ---")
        print(f"  Cột văn bản dùng: {res['text_col']}")
        print(f"  unk_token: '{res['unk_token']}' (id={res['unk_token_id']})")
        print(f"  Tổng số token trên toàn bộ train: {res['n_tokens_total']:,}")
        print(f"  Số token <unk>: {res['n_unk_total']:,}")
        print(f"  Tỷ lệ token <unk>: {res['unk_ratio_pct']:.4f}%")
        print(f"  Số token trung bình / câu: {res['avg_tokens_per_sentence']:.2f}")

    print("\n" + "=" * 78)
    print("SO SÁNH TRỰC TIẾP")
    print("=" * 78)
    cmp_df = pd.DataFrame([
        {"model": r["model"], "unk_ratio_pct": round(r["unk_ratio_pct"], 4),
         "avg_tokens_per_sentence": round(r["avg_tokens_per_sentence"], 2),
         "n_tokens_total": r["n_tokens_total"], "n_unk_total": r["n_unk_total"]}
        for r in results
    ])
    print(cmp_df.to_string(index=False))

    print("\n" + "=" * 78)
    print(f"5 CÂU MẪU ĐÃ TOKENIZE (cùng {N_SAMPLES} câu cho cả 2 mô hình, chọn ngẫu nhiên seed={SAMPLE_SEED})")
    print("=" * 78)
    sample_idx = train_df.sample(n=N_SAMPLES, random_state=SAMPLE_SEED).index.tolist()
    for i in sample_idx:
        print(f"\n[idx={i}] gốc: {train_df.loc[i, 'sentence']}")
        for res in results:
            text = train_df.loc[i, res["text_col"]]
            toks = res["tokenizer"].tokenize(text)
            n_unk = sum(1 for t in toks if t == res["unk_token"])
            flag = f"  <-- CÓ {n_unk} TOKEN <unk>" if n_unk else ""
            print(f"  [{res['model']}] ({res['text_col']}='{text}')")
            print(f"    -> {toks}{flag}")

    # ------------------------------------------------------------------ #
    # (1) Đếm câu thay đổi khi chuẩn hoá NFC / NFD, trên cột norm_sentence.
    print("\n" + "=" * 78)
    print("(1) SỐ CÂU THAY ĐỔI KHI CHUẨN HOÁ UNICODE (cột norm_sentence, train, n=%d)" % len(train_df))
    print("=" * 78)
    norm_texts = train_df["norm_sentence"].tolist()
    nfstats = nfc_nfd_change_stats(norm_texts)
    print(f"  Số câu thay đổi khi chuẩn hoá về NFC: {nfstats['n_nfc_changed']}/{nfstats['n_total']} "
          f"({nfstats['n_nfc_changed'] / nfstats['n_total'] * 100:.2f}%)")
    print(f"  Số câu thay đổi khi chuẩn hoá về NFD: {nfstats['n_nfd_changed']}/{nfstats['n_total']} "
          f"({nfstats['n_nfd_changed'] / nfstats['n_total'] * 100:.2f}%)")
    if nfstats["n_nfc_changed"] == 0 and nfstats["n_nfd_changed"] > 0:
        print("  => norm_sentence hiện đang ở dạng NFC sẵn (0 câu đổi khi ép NFC; mọi câu có dấu đổi khi ép NFD).")
    elif nfstats["n_nfd_changed"] == 0 and nfstats["n_nfc_changed"] > 0:
        print("  => norm_sentence hiện đang ở dạng NFD sẵn (0 câu đổi khi ép NFD; mọi câu có dấu đổi khi ép NFC).")
    if nfstats["nfc_changed_examples"]:
        print(f"  Ví dụ câu đổi khi ép NFC: {nfstats['nfc_changed_examples']}")
    if nfstats["nfd_changed_examples"]:
        print(f"  Ví dụ câu đổi khi ép NFD: {nfstats['nfd_changed_examples']}")

    # ------------------------------------------------------------------ #
    # (2) Tokenize "giảng viên" ở cả NFC và NFD cho cả 3 tokenizer.
    print("\n" + "=" * 78)
    print("(2) TOKENIZE TỪ MẪU Ở DẠNG NFC vs NFD (ViSoBERT, PhoBERT-v2, XLM-R)")
    print("=" * 78)
    tok_phobert = AutoTokenizer.from_pretrained(MAIN_MODEL_PRETRAINED)
    tokenizers_3 = {
        "ViSoBERT": results[0]["tokenizer"],
        "PhoBERT-v2": tok_phobert,
        "XLM-R": results[1]["tokenizer"],
    }
    probe_word_tokenization(tokenizers_3, PROBE_WORD)

    # ------------------------------------------------------------------ #
    # (3) Số token TB/câu của ViSoBERT sau khi ép NFC, và sau khi ép NFD (toàn bộ train).
    print("\n" + "=" * 78)
    print("(3) SỐ TOKEN TRUNG BÌNH/CÂU CỦA ViSoBERT THEO DẠNG CHUẨN HOÁ (toàn bộ train)")
    print("=" * 78)
    visobert_tok = results[0]["tokenizer"]
    avg_original = results[0]["avg_tokens_per_sentence"]
    avg_nfc = avg_tokens_after_normalize(visobert_tok, norm_texts, "NFC")
    avg_nfd = avg_tokens_after_normalize(visobert_tok, norm_texts, "NFD")
    print(f"  Nguyên trạng (norm_sentence hiện có): {avg_original:.2f} token/câu")
    print(f"  Sau khi ép NFC:                       {avg_nfc:.2f} token/câu")
    print(f"  Sau khi ép NFD:                       {avg_nfd:.2f} token/câu")
    print(f"  (so sánh: XLM-R nguyên trạng = {results[1]['avg_tokens_per_sentence']:.2f} token/câu)")

    # ------------------------------------------------------------------ #
    # (4) Kiểm tra normalizer của tokenizer ViSoBERT + đọc model card.
    print("\n" + "=" * 78)
    print("(4) NORMALIZER CỦA TOKENIZER + MODEL CARD uitnlp/visobert")
    print("=" * 78)
    inspect_normalizer("ViSoBERT", visobert_tok)
    inspect_normalizer("XLM-R", results[1]["tokenizer"])
    inspect_normalizer("PhoBERT-v2", tok_phobert)
    print("\n  (Model card uitnlp/visobert: xem riêng qua WebFetch - không gọi mạng trong script này.)")

    # ------------------------------------------------------------------ #
    # (5) ViSoBERT bản SLOW (use_fast=False) vs bản FAST - từ mẫu + 5 câu mẫu trước đó.
    print("\n" + "=" * 78)
    print("(5) ViSoBERT: BẢN SLOW (use_fast=False) so với BẢN FAST")
    print("=" * 78)
    visobert_slow = AutoTokenizer.from_pretrained("uitnlp/visobert", use_fast=False)
    print(f"  slow.is_fast={visobert_slow.is_fast}, class={type(visobert_slow).__name__} | "
          f"fast.is_fast={visobert_tok.is_fast}, class={type(visobert_tok).__name__}")

    nfc_word = unicodedata.normalize("NFC", PROBE_WORD)
    toks_fast_w = visobert_tok.tokenize(nfc_word)
    toks_slow_w = visobert_slow.tokenize(nfc_word)
    print(f"\n  '{PROBE_WORD}':")
    print(f"    fast -> {toks_fast_w}")
    print(f"    slow -> {toks_slow_w}")
    print(f"    ({'GIỐNG NHAU' if toks_fast_w == toks_slow_w else '**KHÁC NHAU**'})")

    print(f"\n  5 câu mẫu (cùng {N_SAMPLES} câu đã dùng ở trên, idx={sample_idx}):")
    n_diff_samples = 0
    for i in sample_idx:
        text = train_df.loc[i, "norm_sentence"]
        tf = visobert_tok.tokenize(text)
        ts = visobert_slow.tokenize(text)
        same = tf == ts
        n_diff_samples += 0 if same else 1
        print(f"\n  [idx={i}] '{text}'")
        print(f"    fast -> {tf}")
        print(f"    slow -> {ts}")
        print(f"    ({'GIỐNG NHAU' if same else '**KHÁC NHAU**'})")
    print(f"\n  Tổng kết: {N_SAMPLES - n_diff_samples}/{N_SAMPLES} câu mẫu cho kết quả giống hệt nhau giữa slow và fast.")

    # ------------------------------------------------------------------ #
    # (6) Token '▁viên'/'▁giảng'/'▁sinh'/'▁thầy' có trong từ vựng ViSoBERT không + kích thước từ vựng.
    print("\n" + "=" * 78)
    print("(6) KIỂM TRA TỪ VỰNG ViSoBERT + KÍCH THƯỚC TỪ VỰNG")
    print("=" * 78)
    xlmr_tok = results[1]["tokenizer"]
    visobert_vocab_size = len(visobert_tok.get_vocab())
    xlmr_vocab_size = len(xlmr_tok.get_vocab())
    print(f"  Kích thước từ vựng ViSoBERT: {visobert_vocab_size:,} (vocab_size={visobert_tok.vocab_size:,})")
    print(f"  Kích thước từ vựng XLM-R:    {xlmr_vocab_size:,} (vocab_size={xlmr_tok.vocab_size:,})")
    print(f"  Chênh lệch: ViSoBERT nhỏ hơn XLM-R {xlmr_vocab_size - visobert_vocab_size:,} token "
          f"({(1 - visobert_vocab_size / xlmr_vocab_size) * 100:.1f}% nhỏ hơn)" if xlmr_vocab_size > visobert_vocab_size
          else f"  ViSoBERT lớn hơn hoặc bằng XLM-R.")

    unk_id = visobert_tok.unk_token_id
    probe_tokens = ["▁viên", "▁giảng", "▁sinh", "▁thầy"]
    print(f"\n  unk_token_id của ViSoBERT = {unk_id}")
    for t in probe_tokens:
        tid = visobert_tok.convert_tokens_to_ids(t)
        in_vocab = tid != unk_id
        print(f"  '{t}' -> id={tid} {'(CÓ trong từ vựng)' if in_vocab else '(KHÔNG CÓ - map về <unk>)'}")

    # ------------------------------------------------------------------ #
    # (7) Số token trung bình/câu của ViSoBERT BẢN SLOW, trên toàn bộ train.
    print("\n" + "=" * 78)
    print("(7) SỐ TOKEN TRUNG BÌNH/CÂU CỦA ViSoBERT BẢN SLOW (toàn bộ train, n=%d)" % len(train_df))
    print("=" * 78)
    n_tokens_total_slow = 0
    for t in norm_texts:
        n_tokens_total_slow += len(visobert_slow.tokenize(t))
    avg_tokens_slow = n_tokens_total_slow / len(norm_texts) if norm_texts else float("nan")
    print(f"  ViSoBERT bản SLOW:  {avg_tokens_slow:.2f} token/câu (tổng {n_tokens_total_slow:,} token)")
    print(f"  ViSoBERT bản FAST:  {avg_original:.2f} token/câu (tổng {results[0]['n_tokens_total']:,} token)")
    print(f"  XLM-R (fast):       {results[1]['avg_tokens_per_sentence']:.2f} token/câu")
    print(f"  Chênh lệch slow-fast của ViSoBERT: {avg_tokens_slow - avg_original:+.4f} token/câu")

    # ------------------------------------------------------------------ #
    # (8) File SentencePiece GỐC (tải trực tiếp bằng huggingface_hub, KHÔNG qua
    # lớp AutoTokenizer của transformers) - đọc proto thật để biết model_type.
    print("\n" + "=" * 78)
    print("(8) SENTENCEPIECE GỐC - ViSoBERT (tải trực tiếp qua huggingface_hub)")
    print("=" * 78)
    visobert_raw = load_raw_sentencepiece("uitnlp/visobert")
    print(f"  File trong repo: {visobert_raw['files']}")
    if visobert_raw["sp"] is None:
        print("  KHÔNG tìm thấy file .model trong repo - không thể kiểm tra trực tiếp bằng sentencepiece.")
    else:
        print(f"  File .model dùng: {visobert_raw['model_file']}")
        print(f"  trainer_spec.model_type: {visobert_raw['model_type_name']}")
        print(f"  Kích thước từ vựng (sp.get_piece_size()): {visobert_raw['vocab_size']:,}")

        sp_vi = visobert_raw["sp"]
        pieces_word = sp_vi.encode(nfc_word, out_type=str)
        hf_word = visobert_tok.tokenize(nfc_word)
        print(f"\n  '{PROBE_WORD}':")
        print(f"    SentencePiece gốc -> {pieces_word}")
        print(f"    transformers      -> {hf_word}")
        print(f"    ({'GIỐNG NHAU' if pieces_word == hf_word else '**KHÁC NHAU**'})")

        print(f"\n  5 câu mẫu:")
        n_diff_sp = 0
        for i in sample_idx:
            text = train_df.loc[i, "norm_sentence"]
            ps = sp_vi.encode(text, out_type=str)
            pt = visobert_tok.tokenize(text)
            same = ps == pt
            n_diff_sp += 0 if same else 1
            print(f"\n  [idx={i}] '{text}'")
            print(f"    SentencePiece gốc -> {ps}")
            print(f"    transformers      -> {pt}")
            print(f"    ({'GIỐNG NHAU' if same else '**KHÁC NHAU**'})")
        print(f"\n  Tổng kết: {N_SAMPLES - n_diff_sp}/{N_SAMPLES} câu mẫu khớp giữa SentencePiece gốc và transformers.")

        # (3) Token TB/câu qua SentencePieceProcessor trực tiếp, toàn bộ train.
        n_tok_sp_total = sum(len(sp_vi.encode(t, out_type=str)) for t in norm_texts)
        avg_sp = n_tok_sp_total / len(norm_texts) if norm_texts else float("nan")
        print(f"\n  Token TB/câu qua SentencePiece GỐC (toàn bộ train, n={len(norm_texts)}): {avg_sp:.2f} "
              f"(so với transformers fast: {avg_original:.2f})")

    # (4) Đối chứng với XLM-R - lặp lại đúng quy trình (1)-(2) ở trên.
    print("\n" + "=" * 78)
    print("(8b) SENTENCEPIECE GỐC - XLM-R (đối chứng)")
    print("=" * 78)
    xlmr_raw = load_raw_sentencepiece(results[1]["pretrained_name"])
    print(f"  File trong repo: {xlmr_raw['files']}")
    if xlmr_raw["sp"] is None:
        print("  KHÔNG tìm thấy file .model trong repo.")
    else:
        print(f"  File .model dùng: {xlmr_raw['model_file']}")
        print(f"  trainer_spec.model_type: {xlmr_raw['model_type_name']}")
        print(f"  Kích thước từ vựng (sp.get_piece_size()): {xlmr_raw['vocab_size']:,}")

        sp_xlmr = xlmr_raw["sp"]
        pieces_word_x = sp_xlmr.encode(nfc_word, out_type=str)
        hf_word_x = xlmr_tok.tokenize(nfc_word)
        print(f"\n  '{PROBE_WORD}':")
        print(f"    SentencePiece gốc -> {pieces_word_x}")
        print(f"    transformers      -> {hf_word_x}")
        print(f"    ({'GIỐNG NHAU' if pieces_word_x == hf_word_x else '**KHÁC NHAU**'})")

        n_tok_sp_total_x = sum(len(sp_xlmr.encode(t, out_type=str)) for t in norm_texts)
        avg_sp_x = n_tok_sp_total_x / len(norm_texts) if norm_texts else float("nan")
        print(f"\n  Token TB/câu qua SentencePiece GỐC XLM-R (toàn bộ train, n={len(norm_texts)}): {avg_sp_x:.2f} "
              f"(so với transformers fast: {results[1]['avg_tokens_per_sentence']:.2f})")

        if visobert_raw["sp"] is not None:
            print(f"\n  SO SÁNH model_type: ViSoBERT={visobert_raw['model_type_name']} vs XLM-R={xlmr_raw['model_type_name']}")
            print(f"  SO SÁNH vocab_size (sentencepiece gốc): ViSoBERT={visobert_raw['vocab_size']:,} vs XLM-R={xlmr_raw['vocab_size']:,}")


if __name__ == "__main__":
    main()
