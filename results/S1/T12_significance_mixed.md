# T12. Kiểm định phương pháp vs CE, s42-46 (Holm trên p không làm tròn)

| family                | model        | setting   | task      | method       |   delta_obs_pp |   p_rand |   p_rand_holm |   hier_ci95_lo_pp |   hier_ci95_hi_pp |   p_hier |   p_welch | change_vs_3seed   |
|:----------------------|:-------------|:----------|:----------|:-------------|---------------:|---------:|--------------:|------------------:|------------------:|---------:|----------:|:------------------|
| chính (macro-F1)      | phobert-v2   | multitask | sentiment | cb           |          -0.02 |     0.96 |          1.00 |             -1.50 |              1.40 |     0.98 |      0.97 |                   |
| chính (macro-F1)      | phobert-v2   | multitask | topic     | cb           |          -0.30 |     0.45 |          1.00 |             -1.86 |              1.40 |     0.79 |      0.76 |                   |
| chính (macro-F1)      | phobert-v2   | multitask | sentiment | focal        |          -0.74 |     0.08 |          1.00 |             -2.02 |              0.50 |     0.24 |      0.09 |                   |
| chính (macro-F1)      | phobert-v2   | multitask | topic     | focal        |          -0.16 |     0.65 |          1.00 |             -1.55 |              1.23 |     0.87 |      0.84 |                   |
| chính (macro-F1)      | phobert-v2   | multitask | sentiment | logit_adjust |           0.55 |     0.08 |          1.00 |             -0.66 |              1.77 |     0.34 |      0.08 |                   |
| chính (macro-F1)      | phobert-v2   | multitask | topic     | logit_adjust |          -0.04 |     0.84 |          1.00 |             -1.59 |              1.64 |     1.00 |      1.00 |                   |
| chính (macro-F1)      | phobert-v2   | multitask | sentiment | oversample   |          -0.22 |     0.63 |          1.00 |             -1.66 |              1.24 |     0.72 |      0.55 |                   |
| chính (macro-F1)      | phobert-v2   | multitask | topic     | oversample   |          -0.09 |     0.82 |          1.00 |             -1.73 |              1.59 |     0.95 |      0.93 |                   |
| chính (macro-F1)      | phobert-v2   | multitask | sentiment | weighted_ce  |          -0.68 |     0.10 |          1.00 |             -2.00 |              0.71 |     0.33 |      0.12 |                   |
| chính (macro-F1)      | phobert-v2   | multitask | topic     | weighted_ce  |           0.17 |     0.63 |          1.00 |             -1.27 |              1.68 |     0.75 |      0.72 |                   |
| chính (macro-F1)      | visobert-spm | multitask | sentiment | cb           |           0.10 |     0.83 |          1.00 |             -1.40 |              1.72 |     0.82 |      0.77 |                   |
| chính (macro-F1)      | visobert-spm | multitask | topic     | cb           |          -0.00 |     0.99 |          1.00 |             -1.16 |              1.19 |     0.98 |      0.97 |                   |
| chính (macro-F1)      | visobert-spm | multitask | sentiment | focal        |           0.34 |     0.38 |          1.00 |             -1.21 |              2.02 |     0.60 |      0.54 |                   |
| chính (macro-F1)      | visobert-spm | multitask | topic     | focal        |          -0.09 |     0.77 |          1.00 |             -1.37 |              1.11 |     0.82 |      0.76 |                   |
| chính (macro-F1)      | visobert-spm | multitask | sentiment | logit_adjust |           0.65 |     0.05 |          1.00 |             -0.70 |              2.36 |     0.35 |      0.27 |                   |
| chính (macro-F1)      | visobert-spm | multitask | topic     | logit_adjust |           0.02 |     0.86 |          1.00 |             -0.98 |              0.99 |     0.97 |      0.97 |                   |
| chính (macro-F1)      | xlmr         | multitask | sentiment | cb           |           1.19 |     0.01 |          0.36 |             -0.63 |              3.04 |     0.21 |      0.15 | MẤT ý nghĩa       |
| chính (macro-F1)      | xlmr         | multitask | topic     | cb           |          -0.22 |     0.56 |          1.00 |             -1.63 |              1.12 |     0.70 |      0.61 |                   |
| chính (macro-F1)      | xlmr         | multitask | sentiment | focal        |           0.18 |     0.70 |          1.00 |             -1.60 |              1.89 |     0.86 |      0.83 |                   |
| chính (macro-F1)      | xlmr         | multitask | topic     | focal        |          -1.35 |     0.00 |          0.02 |             -2.66 |              0.02 |     0.05 |      0.02 | giữ ý nghĩa       |
| chính (macro-F1)      | xlmr         | multitask | sentiment | logit_adjust |           0.31 |     0.15 |          1.00 |             -1.15 |              1.97 |     0.65 |      0.64 |                   |
| chính (macro-F1)      | xlmr         | multitask | topic     | logit_adjust |          -0.16 |     0.49 |          1.00 |             -1.17 |              0.87 |     0.77 |      0.63 |                   |
| chính (macro-F1)      | phobert-v2   | sentiment | sentiment | cb           |           0.05 |     0.90 |          1.00 |             -1.81 |              2.01 |     0.95 |      0.94 |                   |
| chính (macro-F1)      | phobert-v2   | sentiment | sentiment | focal        |          -0.40 |     0.33 |          1.00 |             -2.30 |              1.60 |     0.71 |      0.67 |                   |
| chính (macro-F1)      | phobert-v2   | sentiment | sentiment | logit_adjust |          -0.01 |     0.81 |          1.00 |             -2.00 |              1.93 |     0.99 |      0.99 |                   |
| chính (macro-F1)      | phobert-v2   | sentiment | sentiment | oversample   |          -0.67 |     0.13 |          1.00 |             -2.41 |              1.33 |     0.50 |      0.45 |                   |
| chính (macro-F1)      | phobert-v2   | sentiment | sentiment | weighted_ce  |          -0.23 |     0.53 |          1.00 |             -1.76 |              1.56 |     0.84 |      0.84 |                   |
| chính (macro-F1)      | phobert-v2   | topic     | topic     | cb           |          -0.05 |     0.87 |          1.00 |             -1.70 |              1.42 |     0.93 |      0.91 |                   |
| chính (macro-F1)      | phobert-v2   | topic     | topic     | focal        |           0.58 |     0.09 |          1.00 |             -1.03 |              2.08 |     0.44 |      0.43 | MẤT ý nghĩa       |
| chính (macro-F1)      | phobert-v2   | topic     | topic     | logit_adjust |           0.18 |     0.12 |          1.00 |             -1.56 |              1.97 |     0.84 |      0.86 |                   |
| chính (macro-F1)      | phobert-v2   | topic     | topic     | oversample   |          -1.06 |     0.01 |          0.28 |             -2.80 |              0.78 |     0.28 |      0.22 |                   |
| chính (macro-F1)      | phobert-v2   | topic     | topic     | weighted_ce  |           0.07 |     0.85 |          1.00 |             -1.53 |              1.65 |     0.91 |      0.91 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | sentiment | cb           |           0.14 |     0.90 |          1.00 |             -3.65 |              4.07 |     0.94 |      0.90 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | topic     | cb           |           0.66 |     0.60 |          1.00 |             -4.08 |              6.04 |     0.72 |      0.68 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | sentiment | focal        |          -2.16 |     0.06 |          1.00 |             -5.72 |              1.35 |     0.22 |      0.06 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | topic     | focal        |           0.62 |     0.59 |          1.00 |             -3.64 |              5.30 |     0.69 |      0.68 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | sentiment | logit_adjust |           1.90 |     0.03 |          0.99 |             -1.25 |              5.37 |     0.22 |      0.02 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | topic     | logit_adjust |           0.49 |     0.45 |          1.00 |             -4.10 |              5.65 |     0.80 |      0.79 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | sentiment | oversample   |          -0.30 |     0.81 |          1.00 |             -4.33 |              3.75 |     0.85 |      0.74 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | topic     | oversample   |           0.40 |     0.76 |          1.00 |             -4.90 |              5.92 |     0.84 |      0.77 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | sentiment | weighted_ce  |          -1.86 |     0.10 |          1.00 |             -5.60 |              1.89 |     0.33 |      0.11 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | multitask | topic     | weighted_ce  |           1.48 |     0.19 |          1.00 |             -2.93 |              6.54 |     0.45 |      0.42 |                   |
| thứ cấp (F1 thiểu số) | visobert-spm | multitask | sentiment | cb           |           0.21 |     0.87 |          1.00 |             -3.99 |              4.91 |     0.85 |      0.81 |                   |
| thứ cấp (F1 thiểu số) | visobert-spm | multitask | topic     | cb           |           0.52 |     0.66 |          1.00 |             -2.82 |              4.11 |     0.72 |      0.59 |                   |
| thứ cấp (F1 thiểu số) | visobert-spm | multitask | sentiment | focal        |           1.02 |     0.33 |          1.00 |             -3.54 |              5.99 |     0.57 |      0.54 |                   |
| thứ cấp (F1 thiểu số) | visobert-spm | multitask | topic     | focal        |          -0.17 |     0.87 |          1.00 |             -4.02 |              3.48 |     0.84 |      0.79 |                   |
| thứ cấp (F1 thiểu số) | visobert-spm | multitask | sentiment | logit_adjust |           2.00 |     0.03 |          0.89 |             -1.90 |              6.85 |     0.33 |      0.27 |                   |
| thứ cấp (F1 thiểu số) | visobert-spm | multitask | topic     | logit_adjust |           0.08 |     0.85 |          1.00 |             -2.76 |              2.92 |     0.98 |      0.96 |                   |
| thứ cấp (F1 thiểu số) | xlmr         | multitask | sentiment | cb           |           3.61 |     0.01 |          0.22 |             -1.41 |              8.82 |     0.15 |      0.11 | MẤT ý nghĩa       |
| thứ cấp (F1 thiểu số) | xlmr         | multitask | topic     | cb           |           1.08 |     0.38 |          1.00 |             -3.35 |              5.59 |     0.68 |      0.59 |                   |
| thứ cấp (F1 thiểu số) | xlmr         | multitask | sentiment | focal        |           0.49 |     0.69 |          1.00 |             -4.30 |              5.32 |     0.87 |      0.83 |                   |
| thứ cấp (F1 thiểu số) | xlmr         | multitask | topic     | focal        |          -1.91 |     0.10 |          1.00 |             -5.89 |              2.06 |     0.34 |      0.19 |                   |
| thứ cấp (F1 thiểu số) | xlmr         | multitask | sentiment | logit_adjust |           1.00 |     0.10 |          1.00 |             -2.99 |              5.44 |     0.60 |      0.56 |                   |
| thứ cấp (F1 thiểu số) | xlmr         | multitask | topic     | logit_adjust |           0.53 |     0.48 |          1.00 |             -2.66 |              3.92 |     0.74 |      0.60 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | sentiment | sentiment | cb           |           0.44 |     0.69 |          1.00 |             -4.72 |              5.87 |     0.85 |      0.84 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | sentiment | sentiment | focal        |          -0.96 |     0.40 |          1.00 |             -6.18 |              4.60 |     0.75 |      0.72 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | sentiment | sentiment | logit_adjust |          -0.06 |     0.75 |          1.00 |             -5.48 |              5.46 |     0.97 |      0.99 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | sentiment | sentiment | oversample   |          -1.11 |     0.36 |          1.00 |             -5.95 |              4.32 |     0.68 |      0.66 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | sentiment | sentiment | weighted_ce  |          -0.61 |     0.57 |          1.00 |             -5.11 |              4.55 |     0.83 |      0.86 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | topic     | topic     | cb           |           1.84 |     0.08 |          1.00 |             -3.25 |              6.60 |     0.46 |      0.43 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | topic     | topic     | focal        |           2.11 |     0.06 |          1.00 |             -2.83 |              6.80 |     0.37 |      0.35 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | topic     | topic     | logit_adjust |           0.62 |     0.13 |          1.00 |             -4.46 |              5.87 |     0.82 |      0.83 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | topic     | topic     | oversample   |          -1.37 |     0.30 |          1.00 |             -6.49 |              4.41 |     0.71 |      0.62 |                   |
| thứ cấp (F1 thiểu số) | phobert-v2   | topic     | topic     | weighted_ce  |           1.45 |     0.22 |          1.00 |             -3.48 |              6.44 |     0.55 |      0.48 |                   |

- Họ chính macro-F1: m = 32; họ thứ cấp F1 thiểu số: m = 32 (Holm riêng).
- p_rand: approximate randomization 10.000 (RNG 54321 / 54322); p_boot: paired bootstrap gộp seed 1.000 (tham khảo); p_hier: bootstrap phân cấp 10.000 (seed + câu), không vào họ Holm; p_welch: Welch t-test trên giá trị theo seed.
- change_vs_3seed: so trạng thái 'còn ý nghĩa sau Holm randomization' với bản 3 seed (s42-44).
