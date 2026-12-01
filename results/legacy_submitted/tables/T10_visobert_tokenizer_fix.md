# T10. ViSoBERT: tokenizer lỗi (cũ, transformers tự chuyển đổi) vs SentencePiece gốc (đã sửa) - đa nhiệm, mean ± std

| model                        | method       |   n_seeds |   avg_tokens_per_sentence_train | macro_f1_sentiment   | macro_f1_topic   | f1_trung_lap   | f1_khac    |
|:-----------------------------|:-------------|----------:|--------------------------------:|:---------------------|:-----------------|:---------------|:-----------|
| ViSoBERT (lỗi tokenizer, cũ) | ce           |         3 |                           26.16 | 75.0 ± 0.6           | 76.8 ± 0.9       | 39.2 ± 1.4     | 51.0 ± 1.9 |
| ViSoBERT (lỗi tokenizer, cũ) | cb           |         3 |                           26.16 | 76.3 ± 0.3           | 76.8 ± 0.7       | 43.7 ± 1.2     | 49.8 ± 0.7 |
| ViSoBERT (lỗi tokenizer, cũ) | focal        |         3 |                           26.16 | 76.2 ± 0.7           | 76.4 ± 0.6       | 44.0 ± 2.1     | 48.9 ± 0.6 |
| ViSoBERT (lỗi tokenizer, cũ) | logit_adjust |         3 |                           26.16 | 76.1 ± 0.4           | 76.9 ± 1.1       | 42.8 ± 1.6     | 50.9 ± 2.1 |
| ViSoBERT                     | ce           |         3 |                           16.48 | 80.2 ± 0.8           | 79.7 ± 0.2       | 51.2 ± 2.5     | 55.2 ± 1.5 |
| ViSoBERT                     | cb           |         3 |                           16.48 | 81.1 ± 0.2           | 79.1 ± 0.2       | 53.6 ± 0.9     | 54.1 ± 0.0 |
| ViSoBERT                     | focal        |         3 |                           16.48 | 80.5 ± 0.8           | 79.9 ± 0.3       | 52.2 ± 2.1     | 56.1 ± 1.3 |
| ViSoBERT                     | logit_adjust |         3 |                           16.48 | 81.3 ± 0.4           | 79.7 ± 0.2       | 54.7 ± 1.3     | 55.6 ± 0.8 |

_`avg_tokens_per_sentence_train`: số token trung bình mỗi câu trên tập train, tính từ cache tokenize THẬT đã dùng để huấn luyện (`attention_mask.sum(dim=1)`), không phải số giả định. 'visobert' (cũ) dùng `AutoTokenizer` của `transformers` (tự chuyển đổi SAI từ SentencePiece-BPE không có `tokenizer.json`); 'visobert-spm' (đã sửa) dùng trực tiếp `SentencePieceProcessor` gốc. Xem `docs/PROTOCOL.md` mục 'Sai khác so với quy trình' và `docs/PROGRESS.md` để biết chi tiết lỗi, cách phát hiện và cách sửa._
