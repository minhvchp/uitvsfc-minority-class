# T19. Test đầy đủ (3,166) vs loại 46 câu trùng train (no46, 3,120) vs loại thêm câu trùng dev (no53, 3,113)

| model        | setting   | task      | method       |   n_seeds | macro full   | macro no46   | macro no53   |   Δmacro no46 |   Δmacro no53 |   min full |   Δmin no46 |   Δmin no53 |
|:-------------|:----------|:----------|:-------------|----------:|:-------------|:-------------|:-------------|--------------:|--------------:|-----------:|------------:|------------:|
| phobert-v2   | multitask | sentiment | ce           |         5 | 83.16 ± 0.43 | 83.10 ± 0.43 | 83.09 ± 0.43 |         -0.06 |         -0.07 |      58.19 |       -0.09 |       -0.09 |
| phobert-v2   | multitask | topic     | ce           |         5 | 80.48 ± 1.24 | 80.14 ± 1.29 | 80.07 ± 1.30 |         -0.34 |         -0.41 |      55.28 |       -1.31 |       -1.65 |
| phobert-v2   | multitask | sentiment | weighted_ce  |         5 | 82.50 ± 0.72 | 82.43 ± 0.72 | 82.42 ± 0.73 |         -0.07 |         -0.07 |      56.38 |       -0.11 |       -0.11 |
| phobert-v2   | multitask | topic     | weighted_ce  |         5 | 80.71 ± 0.63 | 80.40 ± 0.63 | 80.33 ± 0.63 |         -0.31 |         -0.37 |      57.04 |       -1.18 |       -1.48 |
| phobert-v2   | multitask | sentiment | focal        |         5 | 82.42 ± 0.71 | 82.35 ± 0.71 | 82.34 ± 0.71 |         -0.07 |         -0.08 |      56.01 |       -0.12 |       -0.12 |
| phobert-v2   | multitask | topic     | focal        |         5 | 80.36 ± 0.26 | 80.03 ± 0.24 | 79.96 ± 0.23 |         -0.33 |         -0.39 |      56.09 |       -1.24 |       -1.56 |
| phobert-v2   | multitask | sentiment | cb           |         5 | 83.14 ± 0.99 | 83.08 ± 1.00 | 83.08 ± 1.00 |         -0.06 |         -0.07 |      58.34 |       -0.08 |       -0.08 |
| phobert-v2   | multitask | topic     | cb           |         5 | 80.26 ± 0.92 | 79.95 ± 0.94 | 79.89 ± 0.94 |         -0.31 |         -0.37 |      56.2  |       -1.16 |       -1.46 |
| phobert-v2   | multitask | sentiment | oversample   |         5 | 82.92 ± 0.73 | 82.86 ± 0.74 | 82.85 ± 0.74 |         -0.06 |         -0.07 |      57.82 |       -0.09 |       -0.09 |
| phobert-v2   | multitask | topic     | oversample   |         5 | 80.43 ± 0.22 | 80.14 ± 0.23 | 80.08 ± 0.23 |         -0.28 |         -0.34 |      55.85 |       -1.06 |       -1.36 |
| phobert-v2   | multitask | sentiment | logit_adjust |         5 | 83.72 ± 0.46 | 83.67 ± 0.46 | 83.66 ± 0.46 |         -0.05 |         -0.06 |      60.12 |       -0.06 |       -0.06 |
| phobert-v2   | multitask | topic     | logit_adjust |         5 | 80.48 ± 1.25 | 80.16 ± 1.28 | 80.10 ± 1.29 |         -0.32 |         -0.37 |      55.92 |       -1.2  |       -1.51 |
| phobert-v2   | sentiment | sentiment | ce           |         5 | 83.18 ± 1.63 | 83.12 ± 1.65 | 83.11 ± 1.65 |         -0.06 |         -0.07 |      58.26 |       -0.09 |       -0.09 |
| phobert-v2   | sentiment | sentiment | weighted_ce  |         5 | 83.01 ± 0.59 | 82.95 ± 0.60 | 82.94 ± 0.60 |         -0.06 |         -0.07 |      57.84 |       -0.09 |       -0.09 |
| phobert-v2   | sentiment | sentiment | focal        |         5 | 82.81 ± 0.89 | 82.74 ± 0.90 | 82.74 ± 0.90 |         -0.07 |         -0.07 |      57.41 |       -0.1  |       -0.1  |
| phobert-v2   | sentiment | sentiment | cb           |         5 | 83.25 ± 1.16 | 83.19 ± 1.17 | 83.18 ± 1.17 |         -0.06 |         -0.07 |      58.76 |       -0.08 |       -0.08 |
| phobert-v2   | sentiment | sentiment | oversample   |         5 | 82.55 ± 0.47 | 82.48 ± 0.48 | 82.49 ± 0.50 |         -0.07 |         -0.06 |      57.27 |       -0.09 |       -0.06 |
| phobert-v2   | sentiment | sentiment | logit_adjust |         5 | 83.17 ± 1.64 | 83.10 ± 1.66 | 83.10 ± 1.66 |         -0.06 |         -0.07 |      58.2  |       -0.09 |       -0.09 |
| phobert-v2   | topic     | topic     | ce           |         5 | 80.10 ± 1.32 | 79.76 ± 1.36 | 79.69 ± 1.37 |         -0.34 |         -0.41 |      54.25 |       -1.31 |       -1.65 |
| phobert-v2   | topic     | topic     | weighted_ce  |         5 | 80.18 ± 0.68 | 79.87 ± 0.70 | 79.81 ± 0.71 |         -0.31 |         -0.37 |      55.75 |       -1.17 |       -1.47 |
| phobert-v2   | topic     | topic     | focal        |         5 | 80.69 ± 0.84 | 80.36 ± 0.88 | 80.29 ± 0.89 |         -0.33 |         -0.39 |      56.36 |       -1.27 |       -1.59 |
| phobert-v2   | topic     | topic     | cb           |         5 | 80.02 ± 0.73 | 79.70 ± 0.77 | 79.64 ± 0.78 |         -0.32 |         -0.39 |      55.99 |       -1.2  |       -1.52 |
| phobert-v2   | topic     | topic     | oversample   |         5 | 79.12 ± 0.99 | 78.84 ± 0.99 | 78.78 ± 0.98 |         -0.28 |         -0.34 |      53.21 |       -1.04 |       -1.34 |
| phobert-v2   | topic     | topic     | logit_adjust |         5 | 80.26 ± 1.48 | 79.93 ± 1.53 | 79.87 ± 1.54 |         -0.33 |         -0.4  |      54.81 |       -1.27 |       -1.6  |
| xlmr         | multitask | sentiment | ce           |         5 | 81.17 ± 1.28 | 81.09 ± 1.30 | 81.08 ± 1.30 |         -0.09 |         -0.09 |      53.49 |       -0.15 |       -0.15 |
| xlmr         | multitask | topic     | ce           |         5 | 79.90 ± 0.57 | 79.57 ± 0.60 | 79.51 ± 0.60 |         -0.33 |         -0.4  |      54.16 |       -1.27 |       -1.59 |
| xlmr         | multitask | sentiment | focal        |         5 | 81.33 ± 0.92 | 81.25 ± 0.93 | 81.24 ± 0.93 |         -0.08 |         -0.09 |      53.92 |       -0.14 |       -0.14 |
| xlmr         | multitask | topic     | focal        |         5 | 78.57 ± 0.85 | 78.23 ± 0.86 | 78.16 ± 0.86 |         -0.35 |         -0.41 |      52.26 |       -1.3  |       -1.63 |
| xlmr         | multitask | sentiment | cb           |         5 | 82.33 ± 0.99 | 82.26 ± 1.00 | 82.25 ± 1.00 |         -0.07 |         -0.08 |      57.02 |       -0.1  |       -0.1  |
| xlmr         | multitask | topic     | cb           |         5 | 79.65 ± 0.91 | 79.33 ± 0.94 | 79.28 ± 0.95 |         -0.31 |         -0.37 |      55.11 |       -1.17 |       -1.47 |
| xlmr         | multitask | sentiment | logit_adjust |         5 | 81.50 ± 0.76 | 81.42 ± 0.77 | 81.42 ± 0.77 |         -0.08 |         -0.09 |      54.55 |       -0.13 |       -0.13 |
| xlmr         | multitask | topic     | logit_adjust |         5 | 79.75 ± 0.37 | 79.45 ± 0.37 | 79.39 ± 0.37 |         -0.3  |         -0.36 |      54.71 |       -1.13 |       -1.42 |
| visobert-spm | multitask | sentiment | ce           |         5 | 80.56 ± 1.07 | 80.47 ± 1.09 | 80.46 ± 1.09 |         -0.09 |         -0.1  |      52.51 |       -0.16 |       -0.16 |
| visobert-spm | multitask | topic     | ce           |         5 | 79.52 ± 0.59 | 79.19 ± 0.60 | 79.13 ± 0.61 |         -0.33 |         -0.39 |      54.89 |       -1.23 |       -1.55 |
| visobert-spm | multitask | sentiment | focal        |         5 | 80.99 ± 1.01 | 80.91 ± 1.03 | 80.91 ± 1.03 |         -0.07 |         -0.08 |      53.79 |       -0.1  |       -0.1  |
| visobert-spm | multitask | topic     | focal        |         5 | 79.38 ± 0.81 | 79.05 ± 0.87 | 78.99 ± 0.89 |         -0.32 |         -0.39 |      54.53 |       -1.22 |       -1.53 |
| visobert-spm | multitask | sentiment | cb           |         5 | 80.73 ± 0.67 | 80.65 ± 0.69 | 80.65 ± 0.69 |         -0.08 |         -0.08 |      52.93 |       -0.11 |       -0.11 |
| visobert-spm | multitask | topic     | cb           |         5 | 79.53 ± 0.64 | 79.21 ± 0.64 | 79.15 ± 0.64 |         -0.32 |         -0.38 |      55.5  |       -1.19 |       -1.49 |
| visobert-spm | multitask | sentiment | logit_adjust |         5 | 81.26 ± 0.72 | 81.18 ± 0.74 | 81.17 ± 0.74 |         -0.08 |         -0.09 |      54.64 |       -0.11 |       -0.11 |
| visobert-spm | multitask | topic     | logit_adjust |         5 | 79.53 ± 0.65 | 79.21 ± 0.67 | 79.15 ± 0.68 |         -0.32 |         -0.38 |      54.94 |       -1.2  |       -1.5  |
| tfidf-lr     | sentiment | sentiment | none         |         1 | 64.29        | 64.27        | 64.26        |         -0.02 |         -0.03 |      10    |        0.11 |        0.11 |
| tfidf-lr     | topic     | topic     | none         |         1 | 67.98        | 67.38        | 67.41        |         -0.6  |         -0.57 |      24.49 |       -2.27 |       -2.15 |
| tfidf-nb     | sentiment | sentiment | none         |         1 | 59.53        | 59.44        | 59.43        |         -0.09 |         -0.1  |       0    |        0    |        0    |
| tfidf-nb     | topic     | topic     | none         |         1 | 42.12        | 41.96        | 41.96        |         -0.16 |         -0.16 |       0    |        0    |        0    |
| tfidf-svm    | sentiment | sentiment | none         |         1 | 69.50        | 69.23        | 69.21        |         -0.27 |         -0.28 |      24.15 |       -0.63 |       -0.63 |
| tfidf-svm    | topic     | topic     | none         |         1 | 72.03        | 71.42        | 71.46        |         -0.6  |         -0.56 |      36.21 |       -2.28 |       -2.13 |

- 46 câu test trùng train sau chuẩn hoá mạnh (data/interim/test_overlap_ids.json); 7 câu test trùng dev (T19b); 0 câu thuộc cả hai → no53 loại 53 câu.
- mean ± SD ddof = 1 trên các seed; min = F1 Neutral / Other.
