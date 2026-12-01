# T19. Test đầy đủ (3,166) vs loại 46 câu trùng train (no46, 3,120) vs loại thêm câu trùng dev (no53, 3,113)

| model        | setting   | task      | method       |   n_seeds | macro full   | macro no46   | macro no53   |   Δmacro no46 |   Δmacro no53 |   min full |   Δmin no46 |   Δmin no53 |
|:-------------|:----------|:----------|:-------------|----------:|:-------------|:-------------|:-------------|--------------:|--------------:|-----------:|------------:|------------:|
| phobert-v2   | multitask | sentiment | ce           |         5 | 82.66 ± 0.80 | 82.59 ± 0.81 | 82.59 ± 0.81 |         -0.07 |         -0.07 |      56.74 |       -0.11 |       -0.11 |
| phobert-v2   | multitask | topic     | ce           |         5 | 80.67 ± 1.37 | 80.36 ± 1.39 | 80.29 ± 1.40 |         -0.31 |         -0.38 |      56.82 |       -1.19 |       -1.5  |
| phobert-v2   | multitask | sentiment | weighted_ce  |         5 | 83.08 ± 0.96 | 83.02 ± 0.98 | 83.01 ± 0.98 |         -0.06 |         -0.07 |      58.24 |       -0.09 |       -0.09 |
| phobert-v2   | multitask | topic     | weighted_ce  |         5 | 80.95 ± 0.79 | 80.66 ± 0.81 | 80.59 ± 0.81 |         -0.29 |         -0.36 |      58.62 |       -1.1  |       -1.39 |
| phobert-v2   | multitask | sentiment | focal        |         5 | 82.43 ± 0.62 | 82.36 ± 0.63 | 82.35 ± 0.63 |         -0.07 |         -0.08 |      56.23 |       -0.11 |       -0.11 |
| phobert-v2   | multitask | topic     | focal        |         5 | 81.00 ± 0.87 | 80.69 ± 0.90 | 80.63 ± 0.91 |         -0.3  |         -0.37 |      57.64 |       -1.16 |       -1.46 |
| phobert-v2   | multitask | sentiment | cb           |         5 | 83.20 ± 1.03 | 83.14 ± 1.04 | 83.14 ± 1.04 |         -0.06 |         -0.07 |      58.33 |       -0.09 |       -0.09 |
| phobert-v2   | multitask | topic     | cb           |         5 | 80.58 ± 1.03 | 80.27 ± 1.05 | 80.21 ± 1.06 |         -0.31 |         -0.37 |      57.22 |       -1.17 |       -1.48 |
| phobert-v2   | multitask | sentiment | oversample   |         5 | 82.91 ± 0.63 | 82.85 ± 0.63 | 82.84 ± 0.63 |         -0.06 |         -0.07 |      57.99 |       -0.09 |       -0.09 |
| phobert-v2   | multitask | topic     | oversample   |         5 | 79.86 ± 0.76 | 79.56 ± 0.74 | 79.50 ± 0.74 |         -0.3  |         -0.36 |      54.7  |       -1.11 |       -1.41 |
| phobert-v2   | multitask | sentiment | logit_adjust |         5 | 83.04 ± 0.72 | 82.98 ± 0.73 | 82.97 ± 0.73 |         -0.06 |         -0.07 |      58.2  |       -0.08 |       -0.08 |
| phobert-v2   | multitask | topic     | logit_adjust |         5 | 80.62 ± 1.50 | 80.32 ± 1.50 | 80.27 ± 1.49 |         -0.29 |         -0.35 |      57.25 |       -1.11 |       -1.4  |
| phobert-v2   | sentiment | sentiment | ce           |         5 | 82.89 ± 0.95 | 82.83 ± 0.96 | 82.82 ± 0.96 |         -0.07 |         -0.07 |      57.58 |       -0.1  |       -0.1  |
| phobert-v2   | sentiment | sentiment | weighted_ce  |         5 | 82.99 ± 0.54 | 82.93 ± 0.55 | 82.92 ± 0.55 |         -0.06 |         -0.07 |      58.39 |       -0.09 |       -0.09 |
| phobert-v2   | sentiment | sentiment | focal        |         5 | 82.87 ± 1.08 | 82.80 ± 1.10 | 82.79 ± 1.10 |         -0.07 |         -0.07 |      57.51 |       -0.1  |       -0.1  |
| phobert-v2   | sentiment | sentiment | cb           |         5 | 83.08 ± 1.36 | 83.01 ± 1.38 | 83.01 ± 1.38 |         -0.06 |         -0.07 |      58.37 |       -0.09 |       -0.09 |
| phobert-v2   | sentiment | sentiment | oversample   |         5 | 82.20 ± 0.52 | 82.13 ± 0.52 | 82.14 ± 0.55 |         -0.07 |         -0.06 |      56.27 |       -0.11 |       -0.07 |
| phobert-v2   | sentiment | sentiment | logit_adjust |         5 | 83.03 ± 0.87 | 82.97 ± 0.87 | 82.96 ± 0.87 |         -0.06 |         -0.07 |      58    |       -0.09 |       -0.09 |
| phobert-v2   | topic     | topic     | ce           |         5 | 80.32 ± 1.34 | 80.00 ± 1.38 | 79.93 ± 1.39 |         -0.32 |         -0.39 |      55.67 |       -1.21 |       -1.52 |
| phobert-v2   | topic     | topic     | weighted_ce  |         5 | 80.15 ± 1.08 | 79.84 ± 1.12 | 79.78 ± 1.12 |         -0.31 |         -0.37 |      55.49 |       -1.17 |       -1.48 |
| phobert-v2   | topic     | topic     | focal        |         5 | 80.41 ± 0.86 | 80.06 ± 0.90 | 79.98 ± 0.90 |         -0.35 |         -0.43 |      55.41 |       -1.35 |       -1.7  |
| phobert-v2   | topic     | topic     | cb           |         5 | 81.26 ± 1.20 | 80.97 ± 1.24 | 80.91 ± 1.26 |         -0.29 |         -0.35 |      58.91 |       -1.11 |       -1.39 |
| phobert-v2   | topic     | topic     | oversample   |         5 | 79.30 ± 1.33 | 79.03 ± 1.31 | 78.97 ± 1.30 |         -0.27 |         -0.34 |      53.99 |       -1.02 |       -1.31 |
| phobert-v2   | topic     | topic     | logit_adjust |         5 | 80.37 ± 1.54 | 80.07 ± 1.58 | 80.00 ± 1.59 |         -0.31 |         -0.37 |      56.03 |       -1.17 |       -1.48 |
| xlmr         | multitask | sentiment | ce           |         5 | 81.61 ± 0.68 | 81.53 ± 0.69 | 81.52 ± 0.69 |         -0.08 |         -0.09 |      54.45 |       -0.13 |       -0.13 |
| xlmr         | multitask | topic     | ce           |         5 | 79.31 ± 0.75 | 78.96 ± 0.77 | 78.89 ± 0.78 |         -0.35 |         -0.42 |      53.02 |       -1.33 |       -1.68 |
| xlmr         | multitask | sentiment | focal        |         5 | 81.82 ± 0.46 | 81.74 ± 0.46 | 81.73 ± 0.46 |         -0.08 |         -0.08 |      55.21 |       -0.12 |       -0.12 |
| xlmr         | multitask | topic     | focal        |         5 | 79.07 ± 0.93 | 78.73 ± 0.96 | 78.67 ± 0.97 |         -0.34 |         -0.4  |      53.4  |       -1.26 |       -1.59 |
| xlmr         | multitask | sentiment | cb           |         5 | 81.73 ± 0.65 | 81.65 ± 0.66 | 81.64 ± 0.66 |         -0.08 |         -0.09 |      55.22 |       -0.13 |       -0.13 |
| xlmr         | multitask | topic     | cb           |         5 | 79.29 ± 0.76 | 78.95 ± 0.78 | 78.89 ± 0.79 |         -0.34 |         -0.4  |      53.38 |       -1.27 |       -1.6  |
| xlmr         | multitask | sentiment | logit_adjust |         5 | 82.40 ± 0.81 | 82.33 ± 0.82 | 82.32 ± 0.82 |         -0.07 |         -0.08 |      56.83 |       -0.1  |       -0.1  |
| xlmr         | multitask | topic     | logit_adjust |         5 | 79.51 ± 0.72 | 79.18 ± 0.74 | 79.12 ± 0.75 |         -0.33 |         -0.39 |      53.94 |       -1.23 |       -1.55 |
| visobert-spm | multitask | sentiment | ce           |         5 | 80.61 ± 1.17 | 80.52 ± 1.18 | 80.51 ± 1.18 |         -0.09 |         -0.1  |      52.73 |       -0.15 |       -0.15 |
| visobert-spm | multitask | topic     | ce           |         5 | 79.57 ± 0.92 | 79.26 ± 0.95 | 79.20 ± 0.96 |         -0.32 |         -0.38 |      55.66 |       -1.2  |       -1.5  |
| visobert-spm | multitask | sentiment | focal        |         5 | 81.20 ± 0.92 | 81.13 ± 0.95 | 81.12 ± 0.95 |         -0.07 |         -0.08 |      54.73 |       -0.09 |       -0.09 |
| visobert-spm | multitask | topic     | focal        |         5 | 79.54 ± 0.92 | 79.20 ± 0.96 | 79.13 ± 0.97 |         -0.34 |         -0.41 |      54.69 |       -1.29 |       -1.62 |
| visobert-spm | multitask | sentiment | cb           |         5 | 81.30 ± 1.15 | 81.22 ± 1.17 | 81.21 ± 1.17 |         -0.08 |         -0.09 |      54.9  |       -0.12 |       -0.12 |
| visobert-spm | multitask | topic     | cb           |         5 | 79.19 ± 1.24 | 78.89 ± 1.22 | 78.83 ± 1.21 |         -0.3  |         -0.36 |      55.16 |       -1.11 |       -1.4  |
| visobert-spm | multitask | sentiment | logit_adjust |         5 | 81.41 ± 0.74 | 81.34 ± 0.75 | 81.33 ± 0.75 |         -0.08 |         -0.09 |      55.29 |       -0.11 |       -0.11 |
| visobert-spm | multitask | topic     | logit_adjust |         5 | 79.50 ± 0.71 | 79.20 ± 0.74 | 79.14 ± 0.75 |         -0.3  |         -0.36 |      55.36 |       -1.13 |       -1.42 |
| tfidf-lr     | sentiment | sentiment | none         |         1 | 64.29        | 64.27        | 64.26        |         -0.02 |         -0.03 |      10    |        0.11 |        0.11 |
| tfidf-lr     | topic     | topic     | none         |         1 | 67.98        | 67.38        | 67.41        |         -0.6  |         -0.57 |      24.49 |       -2.27 |       -2.15 |
| tfidf-nb     | sentiment | sentiment | none         |         1 | 59.53        | 59.44        | 59.43        |         -0.09 |         -0.1  |       0    |        0    |        0    |
| tfidf-nb     | topic     | topic     | none         |         1 | 42.12        | 41.96        | 41.96        |         -0.16 |         -0.16 |       0    |        0    |        0    |
| tfidf-svm    | sentiment | sentiment | none         |         1 | 69.50        | 69.23        | 69.21        |         -0.27 |         -0.28 |      24.15 |       -0.63 |       -0.63 |
| tfidf-svm    | topic     | topic     | none         |         1 | 72.03        | 71.42        | 71.46        |         -0.6  |         -0.56 |      36.21 |       -2.28 |       -2.13 |

- 46 câu test trùng train sau chuẩn hoá mạnh (data/interim/test_overlap_ids.json); 7 câu test trùng dev (T19b); 0 câu thuộc cả hai → no53 loại 53 câu.
- mean ± SD ddof = 1 trên các seed; min = F1 Neutral / Other.
- Toàn RTX 3090: seed 42-44 = run __hw3090, seed 45-46 = run chính; ViSoBERT (tokenizer lỗi) không có. Bản lẫn máy: T19_dedup_mixed.
