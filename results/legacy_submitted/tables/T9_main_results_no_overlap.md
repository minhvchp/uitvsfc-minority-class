# T9. Kết quả chính trên test đã loại câu trùng với train

| task      | setting   | method                        |   n_seeds | accuracy   | f1_macro       | f1_weighted   |
|:----------|:----------|:------------------------------|----------:|:-----------|:---------------|:--------------|
| sentiment | đa nhiệm  | ce                            |         3 | 93.9 ± 0.2 | 82.9 ± 0.3     | 93.5 ± 0.1    |
| sentiment | đơn nhiệm | ce                            |         3 | 93.9 ± 0.3 | 83.1 ± 1.7     | 93.6 ± 0.4    |
| sentiment | đa nhiệm  | weighted_ce                   |         3 | 93.8 ± 0.3 | 82.4 ± 0.8     | 93.5 ± 0.3    |
| sentiment | đơn nhiệm | weighted_ce                   |         3 | 93.9 ± 0.1 | 82.8 ± 0.5     | 93.6 ± 0.1    |
| sentiment | đa nhiệm  | focal                         |         3 | 93.9 ± 0.2 | 82.3 ± 0.8     | 93.5 ± 0.3    |
| sentiment | đơn nhiệm | focal                         |         3 | 93.7 ± 0.2 | 82.8 ± 1.0     | 93.4 ± 0.3    |
| sentiment | đa nhiệm  | cb                            |         3 | 93.8 ± 0.1 | 83.4 ± 0.2     | 93.6 ± 0.1    |
| sentiment | đơn nhiệm | cb                            |         3 | 93.7 ± 0.3 | 83.1 ± 0.8     | 93.5 ± 0.3    |
| sentiment | đa nhiệm  | oversample                    |         3 | 93.7 ± 0.1 | 82.9 ± 0.8     | 93.5 ± 0.1    |
| sentiment | đơn nhiệm | oversample                    |         3 | 93.5 ± 0.2 | 82.5 ± 0.3     | 93.2 ± 0.0    |
| sentiment | đa nhiệm  | logit_adjust                  |         3 | 93.9 ± 0.2 | **83.9 ± 0.4** | 93.7 ± 0.2    |
| sentiment | đơn nhiệm | logit_adjust (τ=0 ở 3/3 seed) |         3 | 93.9 ± 0.3 | 83.1 ± 1.7     | 93.6 ± 0.4    |
| sentiment | baseline  | tfidf-lr                      |         1 | 89.1 ± —   | 64.3 ± —       | 87.2 ± —      |
| sentiment | baseline  | tfidf-nb                      |         1 | 87.0 ± —   | 59.5 ± —       | 84.6 ± —      |
| sentiment | baseline  | tfidf-svm                     |         1 | 90.0 ± —   | 69.5 ± —       | 88.6 ± —      |
| topic     | đa nhiệm  | ce                            |         3 | 89.6 ± 0.5 | 80.2 ± 1.4     | 89.3 ± 0.6    |
| topic     | đơn nhiệm | ce                            |         3 | 89.3 ± 0.1 | 79.5 ± 0.1     | 89.1 ± 0.1    |
| topic     | đa nhiệm  | weighted_ce                   |         3 | 88.8 ± 0.3 | 80.0 ± 0.4     | 88.8 ± 0.1    |
| topic     | đơn nhiệm | weighted_ce                   |         3 | 88.7 ± 0.6 | 80.2 ± 0.6     | 88.9 ± 0.4    |
| topic     | đa nhiệm  | focal                         |         3 | 88.6 ± 0.2 | 80.0 ± 0.2     | 88.7 ± 0.1    |
| topic     | đơn nhiệm | focal                         |         3 | 89.6 ± 0.2 | 80.8 ± 0.6     | 89.4 ± 0.2    |
| topic     | đa nhiệm  | cb                            |         3 | 88.5 ± 0.3 | 80.3 ± 0.5     | 88.7 ± 0.3    |
| topic     | đơn nhiệm | cb                            |         3 | 88.5 ± 0.2 | 79.5 ± 0.1     | 88.6 ± 0.2    |
| topic     | đa nhiệm  | oversample                    |         3 | 88.6 ± 0.3 | 80.1 ± 0.2     | 88.7 ± 0.1    |
| topic     | đơn nhiệm | oversample                    |         3 | 87.0 ± 1.3 | 78.6 ± 1.0     | 87.5 ± 0.9    |
| topic     | đa nhiệm  | logit_adjust                  |         3 | 89.2 ± 0.7 | 80.3 ± 1.4     | 89.1 ± 0.6    |
| topic     | đơn nhiệm | logit_adjust                  |         3 | 89.2 ± 0.1 | 79.7 ± 0.1     | 89.1 ± 0.1    |
| topic     | baseline  | tfidf-lr                      |         1 | 85.7 ± —   | 68.0 ± —       | 84.3 ± —      |
| topic     | baseline  | tfidf-nb                      |         1 | 77.4 ± —   | 42.1 ± —       | 71.0 ± —      |
| topic     | baseline  | tfidf-svm                     |         1 | 85.8 ± —   | 72.0 ± —       | 85.1 ± —      |

_τ=0 ở mọi seed đã có nghĩa là dò τ theo dev không chọn giá trị nào khác 0 - `logit_adjust` đơn nhiệm cho ra kết quả giống hệt `ce` ở cấu hình đó (mục 12.3)._
