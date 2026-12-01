# T11. Kết quả chính trên test, 5 seed, toàn RTX 3090 (mean ± SD, ddof = 1; điểm %)

| model        | setting   | task      | method       |   n_seeds | hardware              | acc          | macro_f1     | minority_F1   |   minority_P |   minority_R | note                  |
|:-------------|:----------|:----------|:-------------|----------:|:----------------------|:-------------|:-------------|:--------------|-------------:|-------------:|:----------------------|
| phobert-v2   | multitask | sentiment | ce           |         5 | s42,43,44,45,46: 3090 | 93.94 ± 0.17 | 82.66 ± 0.80 | 56.74 ± 2.11  |        72.8  |        46.71 |                       |
| phobert-v2   | multitask | topic     | ce           |         5 | s42,43,44,45,46: 3090 | 89.51 ± 0.62 | 80.67 ± 1.37 | 56.82 ± 3.37  |        61.06 |        53.21 |                       |
| phobert-v2   | multitask | sentiment | weighted_ce  |         5 | s42,43,44,45,46: 3090 | 93.80 ± 0.32 | 83.08 ± 0.96 | 58.24 ± 2.45  |        68.72 |        50.66 |                       |
| phobert-v2   | multitask | topic     | weighted_ce  |         5 | s42,43,44,45,46: 3090 | 88.84 ± 0.68 | 80.95 ± 0.79 | 58.62 ± 1.40  |        60.65 |        56.98 |                       |
| phobert-v2   | multitask | sentiment | focal        |         5 | s42,43,44,45,46: 3090 | 93.78 ± 0.09 | 82.43 ± 0.62 | 56.23 ± 1.87  |        69.21 |        47.43 |                       |
| phobert-v2   | multitask | topic     | focal        |         5 | s42,43,44,45,46: 3090 | 89.34 ± 0.63 | 81.00 ± 0.87 | 57.64 ± 2.44  |        61.52 |        54.84 |                       |
| phobert-v2   | multitask | sentiment | cb           |         5 | s42,43,44,45,46: 3090 | 93.92 ± 0.45 | 83.20 ± 1.03 | 58.33 ± 2.52  |        68.36 |        50.9  |                       |
| phobert-v2   | multitask | topic     | cb           |         5 | s42,43,44,45,46: 3090 | 88.93 ± 0.53 | 80.58 ± 1.03 | 57.22 ± 2.52  |        61.05 |        53.96 |                       |
| phobert-v2   | multitask | sentiment | oversample   |         5 | s42,43,44,45,46: 3090 | 93.56 ± 0.37 | 82.91 ± 0.63 | 57.99 ± 1.32  |        64.16 |        53.29 |                       |
| phobert-v2   | multitask | topic     | oversample   |         5 | s42,43,44,45,46: 3090 | 88.43 ± 0.76 | 79.86 ± 0.76 | 54.70 ± 1.61  |        55.61 |        54.72 |                       |
| phobert-v2   | multitask | sentiment | logit_adjust |         5 | s42,43,44,45,46: 3090 | 93.63 ± 0.41 | 83.04 ± 0.72 | 58.20 ± 1.89  |        64.05 |        54.61 | τ=0.3/0.2/0.3/1.2/0.8 |
| phobert-v2   | multitask | topic     | logit_adjust |         5 | s42,43,44,45,46: 3090 | 89.25 ± 0.95 | 80.62 ± 1.50 | 57.25 ± 2.90  |        58.49 |        56.98 | τ=0.2/0/0.6/0.2/0     |
| phobert-v2   | sentiment | sentiment | ce           |         5 | s42,43,44,45,46: 3090 | 93.86 ± 0.37 | 82.89 ± 0.95 | 57.58 ± 2.36  |        71.56 |        48.5  |                       |
| phobert-v2   | sentiment | sentiment | weighted_ce  |         5 | s42,43,44,45,46: 3090 | 93.63 ± 0.33 | 82.99 ± 0.54 | 58.39 ± 1.19  |        70.44 |        49.94 |                       |
| phobert-v2   | sentiment | sentiment | focal        |         5 | s42,43,44,45,46: 3090 | 93.90 ± 0.16 | 82.87 ± 1.08 | 57.51 ± 3.20  |        73.82 |        47.31 |                       |
| phobert-v2   | sentiment | sentiment | cb           |         5 | s42,43,44,45,46: 3090 | 93.78 ± 0.36 | 83.08 ± 1.36 | 58.37 ± 3.84  |        71.34 |        49.94 |                       |
| phobert-v2   | sentiment | sentiment | oversample   |         5 | s42,43,44,45,46: 3090 | 93.31 ± 0.34 | 82.20 ± 0.52 | 56.27 ± 1.76  |        63.2  |        51.26 |                       |
| phobert-v2   | sentiment | sentiment | logit_adjust |         5 | s42,43,44,45,46: 3090 | 93.84 ± 0.35 | 83.03 ± 0.87 | 58.00 ± 2.21  |        69.57 |        49.94 | τ=0.3/0/0.9/0.3/0     |
| phobert-v2   | topic     | topic     | ce           |         5 | s42,43,44,45,46: 3090 | 89.34 ± 0.51 | 80.32 ± 1.34 | 55.67 ± 3.97  |        58.93 |        53.58 |                       |
| phobert-v2   | topic     | topic     | weighted_ce  |         5 | s42,43,44,45,46: 3090 | 88.89 ± 0.73 | 80.15 ± 1.08 | 55.49 ± 2.65  |        56.77 |        54.72 |                       |
| phobert-v2   | topic     | topic     | focal        |         5 | s42,43,44,45,46: 3090 | 89.60 ± 0.22 | 80.41 ± 0.86 | 55.41 ± 3.10  |        66.78 |        47.8  |                       |
| phobert-v2   | topic     | topic     | cb           |         5 | s42,43,44,45,46: 3090 | 89.17 ± 0.56 | 81.26 ± 1.20 | 58.91 ± 3.20  |        61.57 |        57.48 |                       |
| phobert-v2   | topic     | topic     | oversample   |         5 | s42,43,44,45,46: 3090 | 88.01 ± 1.10 | 79.30 ± 1.33 | 53.99 ± 3.10  |        53.66 |        56.98 |                       |
| phobert-v2   | topic     | topic     | logit_adjust |         5 | s42,43,44,45,46: 3090 | 89.29 ± 0.66 | 80.37 ± 1.54 | 56.03 ± 4.47  |        57.94 |        55.09 | τ=0.2/0.6/0/0/0.2     |
| xlmr         | multitask | sentiment | ce           |         5 | s42,43,44,45,46: 3090 | 93.42 ± 0.22 | 81.61 ± 0.68 | 54.45 ± 1.90  |        69.37 |        44.91 |                       |
| xlmr         | multitask | topic     | ce           |         5 | s42,43,44,45,46: 3090 | 88.88 ± 0.36 | 79.31 ± 0.75 | 53.02 ± 1.71  |        58.91 |        48.81 |                       |
| xlmr         | multitask | sentiment | focal        |         5 | s42,43,44,45,46: 3090 | 93.28 ± 0.08 | 81.82 ± 0.46 | 55.21 ± 1.62  |        64.99 |        48.14 |                       |
| xlmr         | multitask | topic     | focal        |         5 | s42,43,44,45,46: 3090 | 88.57 ± 0.41 | 79.07 ± 0.93 | 53.40 ± 3.12  |        56.07 |        51.19 |                       |
| xlmr         | multitask | sentiment | cb           |         5 | s42,43,44,45,46: 3090 | 93.22 ± 0.20 | 81.73 ± 0.65 | 55.22 ± 2.31  |        68.85 |        46.35 |                       |
| xlmr         | multitask | topic     | cb           |         5 | s42,43,44,45,46: 3090 | 88.58 ± 0.66 | 79.29 ± 0.76 | 53.38 ± 1.95  |        56.63 |        50.69 |                       |
| xlmr         | multitask | sentiment | logit_adjust |         5 | s42,43,44,45,46: 3090 | 93.34 ± 0.34 | 82.40 ± 0.81 | 56.83 ± 2.05  |        63.95 |        51.74 | τ=0.1/0.9/0.9/0.1/0.6 |
| xlmr         | multitask | topic     | logit_adjust |         5 | s42,43,44,45,46: 3090 | 88.75 ± 0.33 | 79.51 ± 0.72 | 53.94 ± 1.77  |        55.94 |        52.2  | τ=0.6/0/0/0.4/0.1     |
| visobert-spm | multitask | sentiment | ce           |         5 | s42,43,44,45,46: 3090 | 92.70 ± 0.21 | 80.61 ± 1.17 | 52.73 ± 3.46  |        66.46 |        44.67 |                       |
| visobert-spm | multitask | topic     | ce           |         5 | s42,43,44,45,46: 3090 | 88.65 ± 0.62 | 79.57 ± 0.92 | 55.66 ± 2.04  |        58.2  |        53.71 |                       |
| visobert-spm | multitask | sentiment | focal        |         5 | s42,43,44,45,46: 3090 | 92.53 ± 0.22 | 81.20 ± 0.92 | 54.73 ± 2.63  |        61.53 |        49.94 |                       |
| visobert-spm | multitask | topic     | focal        |         5 | s42,43,44,45,46: 3090 | 88.70 ± 0.53 | 79.54 ± 0.92 | 54.69 ± 2.53  |        61.3  |        50.69 |                       |
| visobert-spm | multitask | sentiment | cb           |         5 | s42,43,44,45,46: 3090 | 92.63 ± 0.36 | 81.30 ± 1.15 | 54.90 ± 3.23  |        62.05 |        49.7  |                       |
| visobert-spm | multitask | topic     | cb           |         5 | s42,43,44,45,46: 3090 | 87.70 ± 1.26 | 79.19 ± 1.24 | 55.16 ± 2.61  |        54.98 |        58.74 |                       |
| visobert-spm | multitask | sentiment | logit_adjust |         5 | s42,43,44,45,46: 3090 | 92.44 ± 0.44 | 81.41 ± 0.74 | 55.29 ± 2.08  |        58.22 |        54.73 | τ=1.3/0.4/0.5/0/0     |
| visobert-spm | multitask | topic     | logit_adjust |         5 | s42,43,44,45,46: 3090 | 88.36 ± 0.55 | 79.50 ± 0.71 | 55.36 ± 1.74  |        54.71 |        57.11 | τ=0.4/0.3/0.4/0.2/0   |
| tfidf-lr     | sentiment | sentiment | none         |         1 | s0: CPU               | 89.13        | 64.29        | 10.00         |        69.23 |         5.39 |                       |
| tfidf-lr     | topic     | topic     | none         |         1 | s0: CPU               | 85.72        | 67.98        | 24.49         |        64.86 |        15.09 |                       |
| tfidf-nb     | sentiment | sentiment | none         |         1 | s0: CPU               | 86.96        | 59.53        | 0.00          |         0    |         0    |                       |
| tfidf-nb     | topic     | topic     | none         |         1 | s0: CPU               | 77.42        | 42.12        | 0.00          |         0    |         0    |                       |
| tfidf-svm    | sentiment | sentiment | none         |         1 | s0: CPU               | 89.96        | 69.50        | 24.15         |        62.5  |        14.97 |                       |
| tfidf-svm    | topic     | topic     | none         |         1 | s0: CPU               | 85.85        | 72.03        | 36.21         |        57.53 |        26.42 |                       |

- Mọi run trên RTX 3090 (PROTOCOL_REVISION, Sai khác 2026-11-30 22:33): seed 42-44 = run __hw3090 (Q4/Q5), seed 45-46 = run chính (Q1). TF-IDF: CPU.
- ViSoBERT (tokenizer lỗi) chỉ có run trên RTX 4060 nên không có ở bảng này (xem T11_main_5seed_mixed). So từng ô với bản lẫn máy: T11c_3090_vs_mixed.
- minority = Neutral (sentiment) / Other (topic). Mọi cột P/R/F1 từng lớp ở T11_main_5seed.csv.
