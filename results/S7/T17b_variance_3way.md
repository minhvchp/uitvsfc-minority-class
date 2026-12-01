# T17b. Phân rã phương sai: phương pháp × seed × phần cứng

## A. ANOVA 3 yếu tố, η² (%)

| setting      | metric      | term                 | df   | SS    | eta2_pct   |
|:-------------|:------------|:---------------------|:-----|:------|:-----------|
| MT-sentiment | macro_f1    | method               | 2    | 4.25  | 42.93      |
| MT-sentiment | macro_f1    | seed                 | 2    | 0.91  | 9.16       |
| MT-sentiment | macro_f1    | hardware             | 1    | 0.25  | 2.57       |
| MT-sentiment | macro_f1    | method×seed          | 4    | 2.58  | 26.02      |
| MT-sentiment | macro_f1    | method×hardware      | 2    | 0.81  | 8.16       |
| MT-sentiment | macro_f1    | seed×hardware        | 2    | 0.31  | 3.13       |
| MT-sentiment | macro_f1    | method×seed×hardware | 4    | 0.80  | 8.03       |
| MT-sentiment | minority_F1 | method               | 2    | 32.18 | 42.07      |
| MT-sentiment | minority_F1 | seed                 | 2    | 6.63  | 8.67       |
| MT-sentiment | minority_F1 | hardware             | 1    | 2.18  | 2.85       |
| MT-sentiment | minority_F1 | method×seed          | 4    | 20.48 | 26.77      |
| MT-sentiment | minority_F1 | method×hardware      | 2    | 6.77  | 8.85       |
| MT-sentiment | minority_F1 | seed×hardware        | 2    | 3.38  | 4.41       |
| MT-sentiment | minority_F1 | method×seed×hardware | 4    | 4.87  | 6.37       |
| MT-topic     | macro_f1    | method               | 2    | 0.15  | 0.85       |
| MT-topic     | macro_f1    | seed                 | 2    | 7.74  | 44.28      |
| MT-topic     | macro_f1    | hardware             | 1    | 1.85  | 10.61      |
| MT-topic     | macro_f1    | method×seed          | 4    | 4.32  | 24.69      |
| MT-topic     | macro_f1    | method×hardware      | 2    | 0.45  | 2.59       |
| MT-topic     | macro_f1    | seed×hardware        | 2    | 0.49  | 2.81       |
| MT-topic     | macro_f1    | method×seed×hardware | 4    | 2.48  | 14.17      |
| MT-topic     | minority_F1 | method               | 2    | 9.88  | 6.39       |
| MT-topic     | minority_F1 | seed                 | 2    | 64.27 | 41.57      |
| MT-topic     | minority_F1 | hardware             | 1    | 23.55 | 15.23      |
| MT-topic     | minority_F1 | method×seed          | 4    | 40.53 | 26.21      |
| MT-topic     | minority_F1 | method×hardware      | 2    | 0.77  | 0.50       |
| MT-topic     | minority_F1 | seed×hardware        | 2    | 3.15  | 2.04       |
| MT-topic     | minority_F1 | method×seed×hardware | 4    | 12.47 | 8.07       |
| ST-sentiment | macro_f1    | seed                 | 2    | 8.60  | 81.18      |
| ST-sentiment | macro_f1    | hardware             | 1    | 0.34  | 3.20       |
| ST-sentiment | macro_f1    | seed×hardware        | 2    | 1.65  | 15.62      |
| ST-sentiment | minority_F1 | seed                 | 2    | 56.24 | 74.29      |
| ST-sentiment | minority_F1 | hardware             | 1    | 1.91  | 2.52       |
| ST-sentiment | minority_F1 | seed×hardware        | 2    | 17.55 | 23.18      |
| ST-topic     | macro_f1    | seed                 | 2    | 0.43  | 50.72      |
| ST-topic     | macro_f1    | hardware             | 1    | 0.20  | 23.15      |
| ST-topic     | macro_f1    | seed×hardware        | 2    | 0.22  | 26.13      |
| ST-topic     | minority_F1 | seed                 | 2    | 4.10  | 29.87      |
| ST-topic     | minority_F1 | hardware             | 1    | 8.46  | 61.59      |
| ST-topic     | minority_F1 | seed×hardware        | 2    | 1.17  | 8.54       |

## B. Thành phần phương sai (mô hình cộng)

| setting      | metric      | component            | MS    | F     | p_F    | var_component   | sd_component   | share_pct   |
|:-------------|:------------|:---------------------|:------|:------|:-------|:----------------|:---------------|:------------|
| MT-sentiment | macro_f1    | method               | 2.13  | 5.68  | 0.0184 | 0.29            | 0.54           | 42.97       |
| MT-sentiment | macro_f1    | seed                 | 0.45  | 1.21  | 0.3316 | 0.01            | 0.11           | 1.94        |
| MT-sentiment | macro_f1    | hardware             | 0.25  | 0.68  | 0.4259 | 0.00            | 0.00           | 0.00        |
| MT-sentiment | macro_f1    | residual (tương tác) | 0.37  |       |        | 0.37            | 0.61           | 55.09       |
| MT-sentiment | minority_F1 | method               | 16.09 | 5.44  | 0.0208 | 2.19            | 1.48           | 42.03       |
| MT-sentiment | minority_F1 | seed                 | 3.32  | 1.12  | 0.3578 | 0.06            | 0.24           | 1.15        |
| MT-sentiment | minority_F1 | hardware             | 2.18  | 0.74  | 0.4071 | 0.00            | 0.00           | 0.00        |
| MT-sentiment | minority_F1 | residual (tương tác) | 2.96  |       |        | 2.96            | 1.72           | 56.82       |
| MT-topic     | macro_f1    | method               | 0.07  | 0.12  | 0.8920 | 0.00            | 0.00           | 0.00        |
| MT-topic     | macro_f1    | seed                 | 3.87  | 6.00  | 0.0156 | 0.54            | 0.73           | 40.82       |
| MT-topic     | macro_f1    | hardware             | 1.85  | 2.88  | 0.1157 | 0.13            | 0.37           | 10.20       |
| MT-topic     | macro_f1    | residual (tương tác) | 0.64  |       |        | 0.64            | 0.80           | 48.97       |
| MT-topic     | minority_F1 | method               | 4.94  | 1.04  | 0.3829 | 0.03            | 0.18           | 0.28        |
| MT-topic     | minority_F1 | seed                 | 32.14 | 6.77  | 0.0107 | 4.57            | 2.14           | 39.94       |
| MT-topic     | minority_F1 | hardware             | 23.55 | 4.96  | 0.0458 | 2.09            | 1.45           | 18.28       |
| MT-topic     | minority_F1 | residual (tương tác) | 4.74  |       |        | 4.74            | 2.18           | 41.50       |
| ST-sentiment | macro_f1    | seed                 | 4.30  | 5.20  | 0.1613 | 1.74            | 1.32           | 67.74       |
| ST-sentiment | macro_f1    | hardware             | 0.34  | 0.41  | 0.5876 | 0.00            | 0.00           | 0.00        |
| ST-sentiment | macro_f1    | residual (tương tác) | 0.83  |       |        | 0.83            | 0.91           | 32.26       |
| ST-sentiment | minority_F1 | seed                 | 28.12 | 3.20  | 0.2378 | 9.67            | 3.11           | 52.43       |
| ST-sentiment | minority_F1 | hardware             | 1.91  | 0.22  | 0.6867 | 0.00            | 0.00           | 0.00        |
| ST-sentiment | minority_F1 | residual (tương tác) | 8.77  |       |        | 8.77            | 2.96           | 47.57       |
| ST-topic     | macro_f1    | seed                 | 0.22  | 1.94  | 0.3400 | 0.05            | 0.23           | 27.24       |
| ST-topic     | macro_f1    | hardware             | 0.20  | 1.77  | 0.3146 | 0.03            | 0.17           | 14.89       |
| ST-topic     | macro_f1    | residual (tương tác) | 0.11  |       |        | 0.11            | 0.33           | 57.88       |
| ST-topic     | minority_F1 | seed                 | 2.05  | 3.50  | 0.2224 | 0.73            | 0.86           | 18.57       |
| ST-topic     | minority_F1 | hardware             | 8.46  | 14.42 | 0.0629 | 2.62            | 1.62           | 66.55       |
| ST-topic     | minority_F1 | residual (tương tác) | 0.59  |       |        | 0.59            | 0.77           | 14.88       |

## B'. Mô tả trực tiếp

| setting      | metric      | desc_sd_seed_mean   | desc_abs_delta_hw_mean   | desc_abs_delta_hw_max   | desc_signed_delta_hw_mean   |
|:-------------|:------------|:--------------------|:-------------------------|:------------------------|:----------------------------|
| MT-sentiment | macro_f1    | 0.55                | 0.56                     | 1.63                    | -0.24                       |
| MT-sentiment | minority_F1 | 1.51                | 1.69                     | 4.22                    | -0.70                       |
| MT-topic     | macro_f1    | 0.93                | 0.86                     | 2.09                    | 0.64                        |
| MT-topic     | minority_F1 | 2.51                | 2.32                     | 6.72                    | 2.29                        |
| ST-sentiment | macro_f1    | 1.47                | 1.09                     | 1.60                    | -0.48                       |
| ST-sentiment | minority_F1 | 3.77                | 3.45                     | 4.71                    | -1.13                       |
| ST-topic     | macro_f1    | 0.33                | 0.36                     | 0.90                    | 0.36                        |
| ST-topic     | minority_F1 | 1.02                | 2.37                     | 3.11                    | 2.37                        |

## C. Phương pháp vs seed riêng từng máy (3 phương pháp)

| setting      | metric      | hardware                                      | n_seeds   | between_method_range   | seed_range_mean   | seed_range_gt_method_range   | var_method   | var_seed   | ratio_var_method_over_seed   | anova_F   | anova_p   |
|:-------------|:------------|:----------------------------------------------|:----------|:-----------------------|:------------------|:-----------------------------|:-------------|:-----------|:-----------------------------|:----------|:----------|
| MT-sentiment | macro_f1    | 4060 (s42-44)                                 | 3         | 1.05                   | 1.04              | False                        | 0.14         | 0.41       | 0.34                         | 2.01      | 0.21      |
| MT-sentiment | macro_f1    | 3090 (s42-44)                                 | 3         | 1.42                   | 1.06              | False                        | 0.45         | 0.35       | 1.27                         | 4.82      | 0.06      |
| MT-sentiment | macro_f1    | 3090 (s42-46)                                 | 5         | 0.78                   | 2.03              | True                         | 0.02         | 0.70       | 0.03                         | 1.14      | 0.35      |
| MT-sentiment | macro_f1    | lẫn máy, T13-kiểu (s42-44 4060 + s45-46 3090) | 5         | 0.74                   | 1.79              | True                         | 0.07         | 0.56       | 0.12                         | 1.61      | 0.24      |
| MT-sentiment | minority_F1 | 4060 (s42-44)                                 | 3         | 3.24                   | 2.61              | False                        | 1.71         | 2.80       | 0.61                         | 2.84      | 0.14      |
| MT-sentiment | minority_F1 | 3090 (s42-44)                                 | 3         | 3.75                   | 2.99              | False                        | 2.82         | 3.10       | 0.91                         | 3.73      | 0.09      |
| MT-sentiment | minority_F1 | 3090 (s42-46)                                 | 5         | 2.10                   | 5.38              | True                         | 0.25         | 4.77       | 0.05                         | 1.26      | 0.32      |
| MT-sentiment | minority_F1 | lẫn máy, T13-kiểu (s42-44 4060 + s45-46 3090) | 5         | 2.32                   | 4.51              | True                         | 0.99         | 3.50       | 0.28                         | 2.42      | 0.13      |
| MT-topic     | macro_f1    | 4060 (s42-44)                                 | 3         | 0.23                   | 1.61              | True                         | 0.00         | 1.09       | 0.00                         | 0.04      | 0.96      |
| MT-topic     | macro_f1    | 3090 (s42-44)                                 | 3         | 0.59                   | 1.98              | True                         | 0.00         | 1.42       | 0.00                         | 0.18      | 0.84      |
| MT-topic     | macro_f1    | 3090 (s42-46)                                 | 5         | 0.42                   | 2.86              | True                         | 0.00         | 1.23       | 0.00                         | 0.20      | 0.82      |
| MT-topic     | macro_f1    | lẫn máy, T13-kiểu (s42-44 4060 + s45-46 3090) | 5         | 0.22                   | 1.99              | True                         | 0.00         | 0.82       | 0.00                         | 0.08      | 0.93      |
| MT-topic     | minority_F1 | 4060 (s42-44)                                 | 3         | 1.77                   | 5.14              | True                         | 0.00         | 12.58      | 0.00                         | 0.24      | 0.79      |
| MT-topic     | minority_F1 | 3090 (s42-44)                                 | 3         | 1.74                   | 4.15              | True                         | 0.00         | 7.49       | 0.00                         | 0.30      | 0.75      |
| MT-topic     | minority_F1 | 3090 (s42-46)                                 | 5         | 0.82                   | 6.94              | True                         | 0.00         | 7.89       | 0.00                         | 0.11      | 0.90      |
| MT-topic     | minority_F1 | lẫn máy, T13-kiểu (s42-44 4060 + s45-46 3090) | 5         | 0.92                   | 6.08              | True                         | 0.00         | 7.90       | 0.00                         | 0.16      | 0.85      |

- Cấu hình có đủ 2 máy: PhoBERT-v2 đa nhiệm CE/focal γ=2/CB β=0.9999 và đơn nhiệm CE, seed 42-44 trên RTX 4060 (run gốc) và RTX 3090 (__hw3090). XLM-R CE chỉ có s42 trên 3090 nên không vào.
- A: ANOVA 3 yếu tố không lặp (1 run/ô); hạng method×seed×hardware là phần dư. η² = SS/SS_tổng.
- B: mô hình cộng, coi phương pháp/seed/máy là yếu tố ngẫu nhiên, tương tác gộp vào phần dư: σ²_X = max(0, (MS_X − MS_dư)/(số run mỗi mức X)). Phần dư = nhiễu theo từng run (gồm seed×máy: cùng seed nhưng đổi máy ra quỹ đạo khác). Bậc tự do rất nhỏ (2/2/1 vs 12): chỉ để mô tả cỡ.
- C: σ²_method = max(0, (MS_b − MS_w)/S), σ²_seed = MS_w (ANOVA một yếu tố, như T13) với 3 phương pháp, tính riêng trên từng máy.
