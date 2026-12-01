# T4. F1 từng lớp (mean ± std)

| task      | setting   | method                        |   n_seeds | f1_Tiêu cực   | f1_Trung lập   | f1_Tích cực   | f1_Giảng viên   | f1_Chương trình đào tạo - môn học   | f1_Cơ sở vật chất   | f1_Khác    |
|:----------|:----------|:------------------------------|----------:|:--------------|:---------------|:--------------|:----------------|:------------------------------------|:--------------------|:-----------|
| sentiment | đa nhiệm  | ce                            |         3 | 95.6 ± 0.0    | 57.7 ± 0.9     | 95.5 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | đơn nhiệm | ce                            |         3 | 95.6 ± 0.1    | 58.1 ± 4.8     | 95.7 ± 0.3    | nan             | nan                                 | nan                 | nan        |
| sentiment | đa nhiệm  | weighted_ce                   |         3 | 95.6 ± 0.2    | 56.3 ± 2.0     | 95.6 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | đơn nhiệm | weighted_ce                   |         3 | 95.7 ± 0.2    | 57.1 ± 1.7     | 95.6 ± 0.1    | nan             | nan                                 | nan                 | nan        |
| sentiment | đa nhiệm  | focal                         |         3 | 95.7 ± 0.4    | 55.8 ± 2.1     | 95.6 ± 0.1    | nan             | nan                                 | nan                 | nan        |
| sentiment | đơn nhiệm | focal                         |         3 | 95.5 ± 0.1    | 57.7 ± 2.8     | 95.4 ± 0.1    | nan             | nan                                 | nan                 | nan        |
| sentiment | đa nhiệm  | cb                            |         3 | 95.6 ± 0.1    | 59.1 ± 0.4     | 95.7 ± 0.1    | nan             | nan                                 | nan                 | nan        |
| sentiment | đơn nhiệm | cb                            |         3 | 95.4 ± 0.3    | 58.4 ± 1.9     | 95.5 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | đa nhiệm  | oversample                    |         3 | 95.6 ± 0.1    | 57.7 ± 2.3     | 95.5 ± 0.1    | nan             | nan                                 | nan                 | nan        |
| sentiment | đơn nhiệm | oversample                    |         3 | 95.3 ± 0.2    | 57.1 ± 1.1     | 95.3 ± 0.1    | nan             | nan                                 | nan                 | nan        |
| sentiment | đa nhiệm  | logit_adjust                  |         3 | 95.6 ± 0.1    | 60.5 ± 1.0     | 95.7 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | đơn nhiệm | logit_adjust (τ=0 ở 3/3 seed) |         3 | 95.6 ± 0.1    | 58.1 ± 4.8     | 95.7 ± 0.3    | nan             | nan                                 | nan                 | nan        |
| topic     | đa nhiệm  | ce                            |         3 | nan           | nan            | nan           | 94.3 ± 0.2      | 78.2 ± 1.0                          | 94.6 ± 0.4          | 55.0 ± 4.6 |
| topic     | đơn nhiệm | ce                            |         3 | nan           | nan            | nan           | 94.2 ± 0.2      | 78.1 ± 0.2                          | 93.5 ± 0.1          | 53.8 ± 0.4 |
| topic     | đa nhiệm  | weighted_ce                   |         3 | nan           | nan            | nan           | 93.8 ± 0.2      | 77.5 ± 0.4                          | 94.5 ± 0.5          | 55.7 ± 1.5 |
| topic     | đơn nhiệm | weighted_ce                   |         3 | nan           | nan            | nan           | 93.7 ± 0.4      | 78.1 ± 0.5                          | 93.4 ± 0.2          | 56.7 ± 2.1 |
| topic     | đa nhiệm  | focal                         |         3 | nan           | nan            | nan           | 93.7 ± 0.0      | 76.8 ± 0.4                          | 94.2 ± 0.3          | 56.7 ± 0.5 |
| topic     | đơn nhiệm | focal                         |         3 | nan           | nan            | nan           | 94.2 ± 0.1      | 78.3 ± 0.1                          | 94.5 ± 0.5          | 57.6 ± 1.7 |
| topic     | đa nhiệm  | cb                            |         3 | nan           | nan            | nan           | 93.6 ± 0.2      | 77.7 ± 0.7                          | 94.4 ± 0.6          | 56.8 ± 1.9 |
| topic     | đơn nhiệm | cb                            |         3 | nan           | nan            | nan           | 93.7 ± 0.2      | 77.2 ± 0.4                          | 92.8 ± 1.1          | 55.6 ± 1.5 |
| topic     | đa nhiệm  | oversample                    |         3 | nan           | nan            | nan           | 93.6 ± 0.2      | 77.3 ± 0.3                          | 94.9 ± 0.6          | 55.7 ± 0.4 |
| topic     | đơn nhiệm | oversample                    |         3 | nan           | nan            | nan           | 92.6 ± 0.7      | 76.0 ± 1.4                          | 94.0 ± 0.6          | 53.2 ± 2.4 |
| topic     | đa nhiệm  | logit_adjust                  |         3 | nan           | nan            | nan           | 94.0 ± 0.4      | 78.2 ± 1.0                          | 94.1 ± 0.4          | 56.1 ± 3.9 |
| topic     | đơn nhiệm | logit_adjust                  |         3 | nan           | nan            | nan           | 94.2 ± 0.2      | 78.1 ± 0.2                          | 93.5 ± 0.1          | 54.3 ± 0.3 |

_τ=0 ở mọi seed đã có nghĩa là dò τ theo dev không chọn giá trị nào khác 0 - `logit_adjust` đơn nhiệm cho ra kết quả giống hệt `ce` ở cấu hình đó (mục 12.3)._
