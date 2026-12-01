# T11b. Bảng 2 cũ (đa nhiệm, seed 42-44) đối chiếu với 5 seed

| model      | method       | metric         | manuscript   |   mean_3seed |   sd_ddof0_3seed |   sd_ddof1_3seed |   n5 |   mean_5seed |   sd_ddof1_5seed |   delta_mean_5_minus_3 |   audit_mean | match_audit   |
|:-----------|:-------------|:---------------|:-------------|-------------:|-----------------:|-----------------:|-----:|-------------:|-----------------:|-----------------------:|-------------:|:--------------|
| phobert-v2 | ce           | Sent. macro-F1 | 83.0 ± 0.3   |        82.96 |             0.34 |             0.41 |    5 |        83.16 |             0.43 |                   0.20 |        82.96 | True          |
| phobert-v2 | ce           | Neutral F1     | 57.7 ± 0.9   |        57.72 |             0.94 |             1.15 |    5 |        58.19 |             1.10 |                   0.47 |        57.72 | True          |
| phobert-v2 | ce           | Topic macro-F1 | 80.5 ± 1.4   |        80.52 |             1.37 |             1.68 |    5 |        80.48 |             1.24 |                  -0.04 |        80.52 | True          |
| phobert-v2 | ce           | Other F1       | 55.0 ± 4.6   |        54.99 |             4.61 |             5.64 |    5 |        55.28 |             4.01 |                   0.29 |        54.99 | True          |
| phobert-v2 | weighted_ce  | Sent. macro-F1 | 82.5 ± 0.8   |        82.50 |             0.79 |             0.97 |    5 |        82.50 |             0.72 |                   0.00 |        82.50 | True          |
| phobert-v2 | weighted_ce  | Neutral F1     | 56.3 ± 2.0   |        56.26 |             1.98 |             2.43 |    5 |        56.38 |             1.86 |                   0.12 |        56.26 | True          |
| phobert-v2 | weighted_ce  | Topic macro-F1 | 80.4 ± 0.4   |        80.36 |             0.45 |             0.55 |    5 |        80.71 |             0.63 |                   0.35 |        80.36 | True          |
| phobert-v2 | weighted_ce  | Other F1       | 55.7 ± 1.5   |        55.70 |             1.51 |             1.85 |    5 |        57.04 |             2.26 |                   1.35 |        55.70 | True          |
| phobert-v2 | focal        | Sent. macro-F1 | 82.4 ± 0.8   |        82.39 |             0.82 |             1.00 |    5 |        82.42 |             0.71 |                   0.02 |        82.39 | True          |
| phobert-v2 | focal        | Neutral F1     | 55.8 ± 2.1   |        55.84 |             2.13 |             2.61 |    5 |        56.01 |             1.86 |                   0.17 |        55.84 | True          |
| phobert-v2 | focal        | Topic macro-F1 | 80.4 ± 0.2   |        80.35 |             0.19 |             0.24 |    5 |        80.36 |             0.26 |                   0.00 |        80.35 | True          |
| phobert-v2 | focal        | Other F1       | 56.7 ± 0.5   |        56.71 |             0.48 |             0.59 |    5 |        56.09 |             1.08 |                  -0.62 |        56.71 | True          |
| phobert-v2 | cb           | Sent. macro-F1 | 83.4 ± 0.2   |        83.45 |             0.21 |             0.26 |    5 |        83.14 |             0.99 |                  -0.30 |        83.45 | True          |
| phobert-v2 | cb           | Neutral F1     | 59.1 ± 0.4   |        59.08 |             0.42 |             0.51 |    5 |        58.34 |             2.41 |                  -0.74 |        59.08 | True          |
| phobert-v2 | cb           | Topic macro-F1 | 80.6 ± 0.5   |        80.58 |             0.51 |             0.62 |    5 |        80.26 |             0.92 |                  -0.33 |        80.58 | True          |
| phobert-v2 | cb           | Other F1       | 56.8 ± 1.9   |        56.76 |             1.92 |             2.36 |    5 |        56.20 |             2.54 |                  -0.56 |        56.76 | True          |
| phobert-v2 | oversample   | Sent. macro-F1 | 82.9 ± 0.7   |        82.95 |             0.75 |             0.92 |    5 |        82.92 |             0.73 |                  -0.02 |        82.95 | True          |
| phobert-v2 | oversample   | Neutral F1     | 57.7 ± 2.3   |        57.74 |             2.30 |             2.81 |    5 |        57.82 |             2.09 |                   0.09 |        57.74 | True          |
| phobert-v2 | oversample   | Topic macro-F1 | 80.4 ± 0.2   |        80.40 |             0.22 |             0.27 |    5 |        80.43 |             0.22 |                   0.03 |        80.40 | True          |
| phobert-v2 | oversample   | Other F1       | 55.7 ± 0.4   |        55.74 |             0.42 |             0.51 |    5 |        55.85 |             0.46 |                   0.11 |        55.74 | True          |
| phobert-v2 | logit_adjust | Sent. macro-F1 | 83.9 ± 0.4   |        83.92 |             0.42 |             0.52 |    5 |        83.72 |             0.46 |                  -0.20 |        83.92 | True          |
| phobert-v2 | logit_adjust | Neutral F1     | 60.5 ± 1.0   |        60.49 |             1.04 |             1.27 |    5 |        60.12 |             1.04 |                  -0.37 |        60.49 | True          |
| phobert-v2 | logit_adjust | Topic macro-F1 | 80.6 ± 1.3   |        80.60 |             1.34 |             1.64 |    5 |        80.48 |             1.25 |                  -0.12 |        80.60 | True          |
| phobert-v2 | logit_adjust | Other F1       | 56.1 ± 3.9   |        56.11 |             3.95 |             4.84 |    5 |        55.92 |             3.44 |                  -0.19 |        56.11 | True          |
| xlmr       | ce           | Sent. macro-F1 | 80.8 ± 1.2   |        80.80 |             1.22 |             1.50 |    5 |        81.17 |             1.28 |                   0.37 |        80.80 | True          |
| xlmr       | ce           | Neutral F1     | 52.4 ± 3.2   |        52.44 |             3.21 |             3.93 |    5 |        53.49 |             3.40 |                   1.05 |        52.44 | True          |
| xlmr       | ce           | Topic macro-F1 | 80.2 ± 0.5   |        80.18 |             0.45 |             0.55 |    5 |        79.90 |             0.57 |                  -0.27 |        80.18 | True          |
| xlmr       | ce           | Other F1       | 55.1 ± 1.4   |        55.08 |             1.40 |             1.71 |    5 |        54.16 |             1.85 |                  -0.92 |        55.08 | True          |
| xlmr       | focal        | Sent. macro-F1 | 81.2 ± 1.0   |        81.16 |             1.00 |             1.22 |    5 |        81.33 |             0.92 |                   0.17 |        81.16 | True          |
| xlmr       | focal        | Neutral F1     | 53.7 ± 3.1   |        53.72 |             3.09 |             3.78 |    5 |        53.92 |             2.76 |                   0.21 |        53.72 | True          |
| xlmr       | focal        | Topic macro-F1 | 78.4 ± 0.4   |        78.43 |             0.39 |             0.48 |    5 |        78.57 |             0.85 |                   0.15 |        78.43 | True          |
| xlmr       | focal        | Other F1       | 52.3 ± 0.4   |        52.30 |             0.42 |             0.52 |    5 |        52.26 |             2.30 |                  -0.04 |        52.30 | True          |
| xlmr       | cb           | Sent. macro-F1 | 83.0 ± 0.4   |        82.96 |             0.45 |             0.55 |    5 |        82.33 |             0.99 |                  -0.64 |        82.96 | True          |
| xlmr       | cb           | Neutral F1     | 58.9 ± 0.9   |        58.90 |             0.89 |             1.09 |    5 |        57.02 |             2.85 |                  -1.88 |        58.90 | True          |
| xlmr       | cb           | Topic macro-F1 | 80.2 ± 0.4   |        80.24 |             0.43 |             0.53 |    5 |        79.65 |             0.91 |                  -0.60 |        80.24 | True          |
| xlmr       | cb           | Other F1       | 57.3 ± 1.3   |        57.25 |             1.27 |             1.56 |    5 |        55.11 |             3.19 |                  -2.14 |        57.25 | True          |
| xlmr       | logit_adjust | Sent. macro-F1 | 81.2 ± 0.7   |        81.23 |             0.71 |             0.87 |    5 |        81.50 |             0.76 |                   0.27 |        81.23 | True          |
| xlmr       | logit_adjust | Neutral F1     | 53.8 ± 1.6   |        53.78 |             1.61 |             1.97 |    5 |        54.55 |             1.81 |                   0.77 |        53.78 | True          |
| xlmr       | logit_adjust | Topic macro-F1 | 79.7 ± 0.4   |        79.73 |             0.38 |             0.47 |    5 |        79.75 |             0.37 |                   0.02 |        79.73 | True          |
| xlmr       | logit_adjust | Other F1       | 54.9 ± 0.5   |        54.88 |             0.53 |             0.64 |    5 |        54.71 |             1.15 |                  -0.17 |        54.88 | True          |

- Bản thảo dùng SD ddof = 0 (cột sd_ddof0_3seed); mọi bảng mới dùng ddof = 1.
- Tái lập Bảng 2 từ runs/: 40/40 ô mean khớp audit/table2_check.csv.
