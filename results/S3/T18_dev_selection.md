# T18. Dev (và test) của mọi phương pháp Phase 1, PhoBERT-v2, 5 seed (mean ± SD, ddof = 1)

| setting   | task      | method       |   n_seeds | dev macro-F1   | test macro-F1   |   dev_rank |   test_rank |   dev min F1 |   test min F1 |
|:----------|:----------|:-------------|----------:|:---------------|:----------------|-----------:|------------:|-------------:|--------------:|
| multitask | sentiment | ce           |         5 | 87.31 ± 0.64   | 83.16 ± 0.43    |          3 |           2 |        69.35 |         58.19 |
| multitask | sentiment | weighted_ce  |         5 | 87.23 ± 0.70   | 82.50 ± 0.72    |          5 |           5 |        68.92 |         56.38 |
| multitask | sentiment | focal        |         5 | 87.27 ± 0.79   | 82.42 ± 0.71    |          4 |           6 |        69.05 |         56.01 |
| multitask | sentiment | cb           |         5 | 87.53 ± 0.39   | 83.14 ± 0.99    |          2 |           3 |        69.48 |         58.34 |
| multitask | sentiment | oversample   |         5 | 86.34 ± 0.60   | 82.92 ± 0.73    |          6 |           4 |        66.45 |         57.82 |
| multitask | sentiment | logit_adjust |         5 | 87.63 ± 0.38   | 83.72 ± 0.46    |          1 |           1 |        70.39 |         60.12 |
| multitask | topic     | ce           |         5 | 81.62 ± 0.81   | 80.48 ± 1.24    |          2 |           2 |        59.26 |         55.28 |
| multitask | topic     | weighted_ce  |         5 | 80.81 ± 0.52   | 80.71 ± 0.63    |          5 |           1 |        58.38 |         57.04 |
| multitask | topic     | focal        |         5 | 81.11 ± 0.51   | 80.36 ± 0.26    |          3 |           5 |        58.69 |         56.09 |
| multitask | topic     | cb           |         5 | 81.08 ± 0.65   | 80.26 ± 0.92    |          4 |           6 |        59.87 |         56.2  |
| multitask | topic     | oversample   |         5 | 79.76 ± 0.77   | 80.43 ± 0.22    |          6 |           4 |        55.61 |         55.85 |
| multitask | topic     | logit_adjust |         5 | 81.89 ± 0.57   | 80.48 ± 1.25    |          1 |           3 |        60.04 |         55.92 |
| multitask | mean2     | ce           |         5 | 84.46 ± 0.18   | 81.82 ± 0.60    |          2 |           2 |       nan    |        nan    |
| multitask | mean2     | weighted_ce  |         5 | 84.02 ± 0.24   | 81.60 ± 0.59    |          5 |           5 |       nan    |        nan    |
| multitask | mean2     | focal        |         5 | 84.19 ± 0.56   | 81.39 ± 0.43    |          4 |           6 |       nan    |        nan    |
| multitask | mean2     | cb           |         5 | 84.31 ± 0.42   | 81.70 ± 0.90    |          3 |           3 |       nan    |        nan    |
| multitask | mean2     | oversample   |         5 | 83.05 ± 0.48   | 81.67 ± 0.34    |          6 |           4 |       nan    |        nan    |
| multitask | mean2     | logit_adjust |         5 | 84.76 ± 0.18   | 82.10 ± 0.82    |          1 |           1 |       nan    |        nan    |
| sentiment | sentiment | ce           |         5 | 88.04 ± 0.45   | 83.18 ± 1.63    |          2 |           2 |        71.45 |         58.26 |
| sentiment | sentiment | weighted_ce  |         5 | 87.62 ± 0.33   | 83.01 ± 0.59    |          3 |           4 |        69.88 |         57.84 |
| sentiment | sentiment | focal        |         5 | 87.45 ± 0.58   | 82.81 ± 0.89    |          5 |           5 |        69.42 |         57.41 |
| sentiment | sentiment | cb           |         5 | 87.49 ± 0.81   | 83.25 ± 1.16    |          4 |           1 |        69.56 |         58.76 |
| sentiment | sentiment | oversample   |         5 | 86.46 ± 0.53   | 82.55 ± 0.47    |          6 |           6 |        67.03 |         57.27 |
| sentiment | sentiment | logit_adjust |         5 | 88.07 ± 0.44   | 83.17 ± 1.64    |          1 |           3 |        71.53 |         58.2  |
| topic     | topic     | ce           |         5 | 81.72 ± 0.82   | 80.10 ± 1.32    |          2 |           4 |        59.92 |         54.25 |
| topic     | topic     | weighted_ce  |         5 | 81.00 ± 0.47   | 80.18 ± 0.68    |          5 |           3 |        59.05 |         55.75 |
| topic     | topic     | focal        |         5 | 81.71 ± 0.74   | 80.69 ± 0.84    |          3 |           1 |        60.46 |         56.36 |
| topic     | topic     | cb           |         5 | 81.16 ± 0.41   | 80.02 ± 0.73    |          4 |           5 |        59.17 |         55.99 |
| topic     | topic     | oversample   |         5 | 80.07 ± 0.65   | 79.12 ± 0.99    |          6 |           6 |        57.62 |         53.21 |
| topic     | topic     | logit_adjust |         5 | 81.79 ± 0.85   | 80.26 ± 1.48    |          1 |           2 |        60.15 |         54.81 |

- task = mean2: trung bình macro-F1 2 task (tiêu chí chọn trên dev của đa nhiệm).
- logit_adjust chọn τ bằng chính macro-F1 dev (τ = 0 nằm trong lưới) nên dev của nó ≥ dev của CE theo cấu trúc; hạng dev của logit_adjust là lạc quan.
- multitask/sentiment: dev chọn logit_adjust → hạng test 1
- multitask/topic: dev chọn logit_adjust → hạng test 3
- multitask/mean2: dev chọn logit_adjust → hạng test 1
- sentiment/sentiment: dev chọn logit_adjust → hạng test 3
- topic/topic: dev chọn logit_adjust → hạng test 2
