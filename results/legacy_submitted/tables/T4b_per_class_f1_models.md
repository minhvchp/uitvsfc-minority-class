# T4b. F1 từng lớp theo mô hình (đa nhiệm, mean ± std, CE/CB/Focal/Logit adj.)

| task      | model      | method       |   n_seeds | f1_Tiêu cực   | f1_Trung lập   | f1_Tích cực   | f1_Giảng viên   | f1_Chương trình đào tạo - môn học   | f1_Cơ sở vật chất   | f1_Khác    |
|:----------|:-----------|:-------------|----------:|:--------------|:---------------|:--------------|:----------------|:------------------------------------|:--------------------|:-----------|
| sentiment | PhoBERT-v2 | ce           |         3 | 95.6 ± 0.0    | 57.7 ± 0.9     | 95.5 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | PhoBERT-v2 | cb           |         3 | 95.6 ± 0.1    | 59.1 ± 0.4     | 95.7 ± 0.1    | nan             | nan                                 | nan                 | nan        |
| sentiment | PhoBERT-v2 | focal        |         3 | 95.7 ± 0.4    | 55.8 ± 2.1     | 95.6 ± 0.1    | nan             | nan                                 | nan                 | nan        |
| sentiment | PhoBERT-v2 | logit_adjust |         3 | 95.6 ± 0.1    | 60.5 ± 1.0     | 95.7 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | ViSoBERT   | ce           |         3 | 94.7 ± 0.1    | 51.2 ± 2.5     | 94.6 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | ViSoBERT   | cb           |         3 | 94.9 ± 0.2    | 53.6 ± 0.9     | 94.7 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | ViSoBERT   | focal        |         3 | 94.6 ± 0.3    | 52.2 ± 2.1     | 94.6 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | ViSoBERT   | logit_adjust |         3 | 94.6 ± 0.2    | 54.7 ± 1.3     | 94.7 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | XLM-R      | ce           |         3 | 94.9 ± 0.5    | 52.4 ± 3.2     | 95.1 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | XLM-R      | cb           |         3 | 94.9 ± 0.4    | 58.9 ± 0.9     | 95.1 ± 0.1    | nan             | nan                                 | nan                 | nan        |
| sentiment | XLM-R      | focal        |         3 | 94.8 ± 0.2    | 53.7 ± 3.1     | 95.0 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| sentiment | XLM-R      | logit_adjust |         3 | 94.9 ± 0.5    | 53.8 ± 1.6     | 95.0 ± 0.2    | nan             | nan                                 | nan                 | nan        |
| topic     | PhoBERT-v2 | ce           |         3 | nan           | nan            | nan           | 94.3 ± 0.2      | 78.2 ± 1.0                          | 94.6 ± 0.4          | 55.0 ± 4.6 |
| topic     | PhoBERT-v2 | cb           |         3 | nan           | nan            | nan           | 93.6 ± 0.2      | 77.7 ± 0.7                          | 94.4 ± 0.6          | 56.8 ± 1.9 |
| topic     | PhoBERT-v2 | focal        |         3 | nan           | nan            | nan           | 93.7 ± 0.0      | 76.8 ± 0.4                          | 94.2 ± 0.3          | 56.7 ± 0.5 |
| topic     | PhoBERT-v2 | logit_adjust |         3 | nan           | nan            | nan           | 94.0 ± 0.4      | 78.2 ± 1.0                          | 94.1 ± 0.4          | 56.1 ± 3.9 |
| topic     | ViSoBERT   | ce           |         3 | nan           | nan            | nan           | 93.8 ± 0.2      | 76.8 ± 0.3                          | 92.9 ± 0.6          | 55.2 ± 1.5 |
| topic     | ViSoBERT   | cb           |         3 | nan           | nan            | nan           | 93.2 ± 0.1      | 76.4 ± 0.2                          | 92.6 ± 0.7          | 54.1 ± 0.0 |
| topic     | ViSoBERT   | focal        |         3 | nan           | nan            | nan           | 93.7 ± 0.1      | 76.6 ± 0.5                          | 93.4 ± 0.5          | 56.1 ± 1.3 |
| topic     | ViSoBERT   | logit_adjust |         3 | nan           | nan            | nan           | 93.7 ± 0.2      | 76.6 ± 0.3                          | 93.1 ± 0.2          | 55.6 ± 0.8 |
| topic     | XLM-R      | ce           |         3 | nan           | nan            | nan           | 93.9 ± 0.0      | 78.3 ± 0.4                          | 93.4 ± 0.8          | 55.1 ± 1.4 |
| topic     | XLM-R      | cb           |         3 | nan           | nan            | nan           | 93.7 ± 0.2      | 77.6 ± 0.2                          | 92.4 ± 0.9          | 57.3 ± 1.3 |
| topic     | XLM-R      | focal        |         3 | nan           | nan            | nan           | 93.6 ± 0.3      | 76.7 ± 0.3                          | 91.1 ± 2.3          | 52.3 ± 0.4 |
| topic     | XLM-R      | logit_adjust |         3 | nan           | nan            | nan           | 93.5 ± 0.4      | 77.7 ± 0.2                          | 92.9 ± 0.9          | 54.9 ± 0.5 |
