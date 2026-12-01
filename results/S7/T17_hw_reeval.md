# T17. Kiểm tra tái lập và phần cứng

## A. R0.3: nạp checkpoint cũ (4060), dự đoán lại trên 3090

| run_name                         | split   | task      |    n |   n_pred_diff |   pct_pred_diff |   max_abs_logit_diff |   mean_abs_logit_diff |   macro_f1_old |   macro_f1_new |   delta_macro_f1 | pass   |
|:---------------------------------|:--------|:----------|-----:|--------------:|----------------:|---------------------:|----------------------:|---------------:|---------------:|-----------------:|:-------|
| multitask__phobert-v2__ce__s42   | dev     | sentiment | 1583 |             0 |               0 |            2.372e-05 |             5.33e-07  |          86.45 |          86.45 |                0 | True   |
| multitask__phobert-v2__ce__s42   | dev     | topic     | 1583 |             0 |               0 |            1.329e-05 |             5.13e-07  |          82.76 |          82.76 |                0 | True   |
| multitask__phobert-v2__ce__s42   | test    | sentiment | 3166 |             0 |               0 |            2.551e-05 |             5.593e-07 |          82.82 |          82.82 |                0 | True   |
| multitask__phobert-v2__ce__s42   | test    | topic     | 3166 |             0 |               0 |            1.814e-05 |             5.294e-07 |          79.25 |          79.25 |                0 | True   |
| multitask__xlmr__ce__s42         | dev     | sentiment | 1583 |             0 |               0 |            1.547e-05 |             1.079e-06 |          84.37 |          84.37 |                0 | True   |
| multitask__xlmr__ce__s42         | dev     | topic     | 1583 |             0 |               0 |            1.118e-05 |             1.062e-06 |          79.04 |          79.04 |                0 | True   |
| multitask__xlmr__ce__s42         | test    | sentiment | 3166 |             0 |               0 |            4.527e-05 |             1.146e-06 |          79.18 |          79.18 |                0 | True   |
| multitask__xlmr__ce__s42         | test    | topic     | 3166 |             0 |               0 |            1.417e-05 |             1.078e-06 |          80.76 |          80.76 |                0 | True   |
| multitask__visobert-spm__ce__s42 | dev     | sentiment | 1583 |             0 |               0 |            9.023e-06 |             1.029e-06 |          83.85 |          83.85 |                0 | True   |
| multitask__visobert-spm__ce__s42 | dev     | topic     | 1583 |             0 |               0 |            9.996e-06 |             9.879e-07 |          79.29 |          79.29 |                0 | True   |
| multitask__visobert-spm__ce__s42 | test    | sentiment | 3166 |             0 |               0 |            1.14e-05  |             1.014e-06 |          80.72 |          80.72 |                0 | True   |
| multitask__visobert-spm__ce__s42 | test    | topic     | 3166 |             0 |               0 |            1.332e-05 |             9.946e-07 |          79.75 |          79.75 |                0 | True   |

## B. R0.4: huấn luyện lại seed 42 trên RTX 3090 (cùng config_hash) so với run gốc trên RTX 4060

| model      | task      |   best_epoch_4060 |   best_epoch_3090 |   dev_mean2_4060 |   dev_mean2_3090 |   macro_f1_4060 |   macro_f1_3090 |   delta_macro_pp |   minF1_4060 |   minF1_3090 |   delta_minF1_pp |   pct_test_pred_differ |   seed_sd_macro_5seed |   abs_delta_over_seed_sd |
|:-----------|:----------|------------------:|------------------:|-----------------:|-----------------:|----------------:|----------------:|-----------------:|-------------:|-------------:|-----------------:|-----------------------:|----------------------:|-------------------------:|
| phobert-v2 | sentiment |              5.00 |              7.00 |            84.60 |            84.34 |           82.82 |           82.60 |            -0.22 |        57.64 |        56.41 |            -1.23 |                   2.65 |                  0.43 |                     0.52 |
| phobert-v2 | topic     |              5.00 |              7.00 |            84.60 |            84.34 |           79.25 |           81.09 |             1.84 |        52.11 |        58.82 |             6.72 |                   3.66 |                  1.24 |                     1.48 |
| xlmr       | sentiment |              3.00 |              4.00 |            81.71 |            83.35 |           79.18 |           81.68 |             2.51 |        48.03 |        54.75 |             6.72 |                   3.63 |                  1.28 |                     1.95 |
| xlmr       | topic     |              3.00 |              4.00 |            81.71 |            83.35 |           80.76 |           78.77 |            -1.99 |        57.05 |        51.76 |            -5.29 |                   6.00 |                  0.57 |                     3.48 |

- Cùng seed, cùng config_hash, khác GPU/driver/phiên bản thư viện/code_hash (7144ac7f2f hoặc fb33b008bb → 00228e6fd5): đây là 'implementation variance'. seed_sd_macro_5seed: SD (ddof = 1) giữa 5 seed của cấu hình đó, để so cỡ.
- Run __hw3090 không thay run cũ và không vào bảng chính.
