# T14. Dò learning rate và kiểm tra độ vững

## A. Dò lr (CE, seed 42)

| model        | lr    | hardware   | dev_sent_macro   | dev_topic_macro   | dev_mean2   | test_sent_macro   | test_topic_macro   | test_F1_Neutral   | test_F1_Other   | chosen   | run                                                                      |
|:-------------|:------|:-----------|:-----------------|:------------------|:------------|:------------------|:-------------------|:------------------|:----------------|:---------|:-------------------------------------------------------------------------|
| xlmr         | 1e-05 | 3090       | 85.21            | 81.65             | 83.43       | 81.76             | 79.37              | 54.81             | 52.26           | True     | multitask__xlmr__ce__s42__lr1e-5                                         |
| xlmr         | 2e-05 | 4060       | 84.37            | 79.04             | 81.71       | 79.18             | 80.76              | 48.03             | 57.05           | False    | multitask__xlmr__ce__s42                                                 |
| xlmr         | 3e-05 | 3090       | 85.77            | 79.04             | 82.41       | 80.25             | 79.01              | 51.01             | 53.12           | False    | multitask__xlmr__ce__s42__lr3e-5                                         |
| xlmr         | 5e-05 | 3090       | 84.60            | 80.50             | 82.55       | 82.48             | 79.21              | 57.04             | 54.48           | False    | multitask__xlmr__ce__s42__lr5e-5                                         |
| xlmr         | 2e-05 | 3090       | 86.49            | 80.21             | 83.35       | 81.68             | 78.77              | 54.75             | 51.76           | False    | multitask__xlmr__ce__s42__hw3090 (tham khảo, không dùng để chọn)         |
| visobert-spm | 1e-05 | 3090       | 83.57            | 80.01             | 81.79       | 80.28             | 80.65              | 51.69             | 57.44           | True     | multitask__visobert-spm__ce__s42__lr1e-5                                 |
| visobert-spm | 2e-05 | 4060       | 83.85            | 79.29             | 81.57       | 80.72             | 79.75              | 52.86             | 54.81           | False    | multitask__visobert-spm__ce__s42                                         |
| visobert-spm | 3e-05 | 3090       | 83.67            | 79.38             | 81.52       | 77.95             | 78.24              | 46.84             | 53.71           | False    | multitask__visobert-spm__ce__s42__lr3e-5                                 |
| visobert-spm | 5e-05 | 3090       | 82.75            | 79.62             | 81.19       | 79.72             | 78.28              | 51.55             | 53.48           | False    | multitask__visobert-spm__ce__s42__lr5e-5                                 |
| visobert-spm | 2e-05 | 3090       | 83.31            | 79.28             | 81.29       | 80.30             | 79.19              | 51.52             | 55.56           | False    | multitask__visobert-spm__ce__s42__hw3090 (tham khảo, không dùng để chọn) |

## B. Độ vững 5 seed

| model        | lr    | method   | task      | n_seeds   | hardware                      | macro_f1     | minority_F1   | dev_mean2    |
|:-------------|:------|:---------|:----------|:----------|:------------------------------|:-------------|:--------------|:-------------|
| xlmr         | 2e-05 | ce       | sentiment | 5         | s42,43,44: 4060; s45,46: 3090 | 81.17 ± 1.28 | 53.49 ± 3.40  | 82.83 ± 0.79 |
| xlmr         | 2e-05 | ce       | topic     | 5         | s42,43,44: 4060; s45,46: 3090 | 79.90 ± 0.57 | 54.16 ± 1.85  | 82.83 ± 0.79 |
| xlmr         | 2e-05 | cb       | sentiment | 5         | s42,43,44: 4060; s45,46: 3090 | 82.33 ± 0.99 | 57.02 ± 2.85  | 83.10 ± 0.37 |
| xlmr         | 2e-05 | cb       | topic     | 5         | s42,43,44: 4060; s45,46: 3090 | 79.65 ± 0.91 | 55.11 ± 3.19  | 83.10 ± 0.37 |
| xlmr         | 1e-05 | ce       | sentiment | 5         | s42,43,44,45,46: 3090         | 81.40 ± 0.36 | 53.79 ± 1.07  | 83.39 ± 0.52 |
| xlmr         | 1e-05 | ce       | topic     | 5         | s42,43,44,45,46: 3090         | 79.06 ± 0.51 | 50.67 ± 1.37  | 83.39 ± 0.52 |
| xlmr         | 1e-05 | cb       | sentiment | 5         | s42,43,44,45,46: 3090         | 82.04 ± 0.81 | 55.98 ± 2.37  | 83.71 ± 0.65 |
| xlmr         | 1e-05 | cb       | topic     | 5         | s42,43,44,45,46: 3090         | 80.28 ± 0.51 | 56.02 ± 1.94  | 83.71 ± 0.65 |
| visobert-spm | 2e-05 | ce       | sentiment | 5         | s42,43,44: 4060; s45,46: 3090 | 80.56 ± 1.07 | 52.51 ± 3.35  | 81.87 ± 0.44 |
| visobert-spm | 2e-05 | ce       | topic     | 5         | s42,43,44: 4060; s45,46: 3090 | 79.52 ± 0.59 | 54.89 ± 1.53  | 81.87 ± 0.44 |
| visobert-spm | 2e-05 | cb       | sentiment | 5         | s42,43,44: 4060; s45,46: 3090 | 80.73 ± 0.67 | 52.93 ± 1.55  | 81.84 ± 0.61 |
| visobert-spm | 2e-05 | cb       | topic     | 5         | s42,43,44: 4060; s45,46: 3090 | 79.53 ± 0.64 | 55.50 ± 1.90  | 81.84 ± 0.61 |
| visobert-spm | 1e-05 | ce       | sentiment | 5         | s42,43,44,45,46: 3090         | 80.55 ± 1.39 | 52.26 ± 3.88  | 81.94 ± 0.48 |
| visobert-spm | 1e-05 | ce       | topic     | 5         | s42,43,44,45,46: 3090         | 80.31 ± 0.57 | 55.97 ± 1.72  | 81.94 ± 0.48 |
| visobert-spm | 1e-05 | cb       | sentiment | 5         | s42,43,44,45,46: 3090         | 81.94 ± 0.35 | 56.55 ± 0.70  | 81.91 ± 0.35 |
| visobert-spm | 1e-05 | cb       | topic     | 5         | s42,43,44,45,46: 3090         | 79.34 ± 0.54 | 55.12 ± 1.12  | 81.91 ± 0.35 |

## C. CB vs CE trong cùng lr (ngoài họ Holm)

| model        | lr    | task      | metric     | n_seeds   | delta_obs_pp   | p_rand   | hier_ci95_lo_pp   | hier_ci95_hi_pp   | p_hier   | p_welch   |
|:-------------|:------|:----------|:-----------|:----------|:---------------|:---------|:------------------|:------------------|:---------|:----------|
| xlmr         | 2e-05 | sentiment | macro_f1   | 5         | 1.19           | 0.0119   | -0.60             | 3.10              | 0.2110   | 0.1521    |
| xlmr         | 2e-05 | sentiment | F1_Neutral | 5         | 3.61           | 0.0067   | -1.32             | 8.74              | 0.1654   | 0.1143    |
| xlmr         | 2e-05 | topic     | macro_f1   | 5         | -0.22          | 0.5751   | -1.60             | 1.14              | 0.7022   | 0.6107    |
| xlmr         | 2e-05 | topic     | F1_Other   | 5         | 1.08           | 0.3761   | -3.33             | 5.44              | 0.6706   | 0.5860    |
| xlmr         | 1e-05 | sentiment | macro_f1   | 5         | 0.67           | 0.1246   | -0.72             | 2.08              | 0.3448   | 0.1579    |
| xlmr         | 1e-05 | sentiment | F1_Neutral | 5         | 2.26           | 0.0611   | -1.53             | 6.29              | 0.2644   | 0.1114    |
| xlmr         | 1e-05 | topic     | macro_f1   | 5         | 1.21           | 0.0016   | -0.04             | 2.49              | 0.0590   | 0.0052    |
| xlmr         | 1e-05 | topic     | F1_Other   | 5         | 5.34           | 0.0002   | 1.15              | 9.55              | 0.0140   | 0.0014    |
| visobert-spm | 2e-05 | sentiment | macro_f1   | 5         | 0.10           | 0.8282   | -1.45             | 1.76              | 0.8312   | 0.7727    |
| visobert-spm | 2e-05 | sentiment | F1_Neutral | 5         | 0.21           | 0.8668   | -4.00             | 4.92              | 0.8376   | 0.8061    |
| visobert-spm | 2e-05 | topic     | macro_f1   | 5         | -0.00          | 0.9909   | -1.15             | 1.19              | 0.9714   | 0.9692    |
| visobert-spm | 2e-05 | topic     | F1_Other   | 5         | 0.52           | 0.6701   | -2.79             | 4.05              | 0.7058   | 0.5939    |
| visobert-spm | 1e-05 | sentiment | macro_f1   | 5         | 1.33           | 0.0029   | -0.27             | 3.30              | 0.1004   | 0.0893    |
| visobert-spm | 1e-05 | sentiment | F1_Neutral | 5         | 4.14           | 0.0009   | -0.12             | 9.51              | 0.0558   | 0.0680    |
| visobert-spm | 1e-05 | topic     | macro_f1   | 5         | -0.96          | 0.0028   | -2.10             | 0.17              | 0.0904   | 0.0238    |
| visobert-spm | 1e-05 | topic     | F1_Other   | 5         | -0.79          | 0.4368   | -4.24             | 2.78              | 0.6104   | 0.3870    |

- A: chọn theo dev macro-F1 TB 2 task (hoà → lr nhỏ hơn). Run lr 2e-5 seed 42 là run cũ (RTX 4060); các lr khác chạy trên RTX 3090. Dòng __hw3090 (2e-5 trên 3090) chỉ để tham khảo, không dùng để chọn (protocol mục 5).
- B: CE và CB ở lr tốt nhất, seed 42-46 (3090) cạnh lr 2e-5 (s42-44 4060, s45-46 3090). Kiểm tra độ vững, không thay bảng chính.
- C: CB vs CE trong cùng lr, randomization 10.000 (RNG 54331/54332) + bootstrap phân cấp 10.000 (RNG 20261201/20261202); p KHÔNG hiệu chỉnh, ngoài họ Holm.
