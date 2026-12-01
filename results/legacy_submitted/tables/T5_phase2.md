# T5. Giai đoạn 2: mô hình × phương pháp

| model      | method       | task      |   n_seeds | accuracy   | f1_macro       | f1_weighted   |
|:-----------|:-------------|:----------|----------:|:-----------|:---------------|:--------------|
| PhoBERT-v2 | ce           | sentiment |         3 | 93.9 ± 0.2 | 83.0 ± 0.3     | 93.6 ± 0.1    |
| PhoBERT-v2 | ce           | topic     |         3 | 89.7 ± 0.5 | 80.5 ± 1.4     | 89.4 ± 0.5    |
| PhoBERT-v2 | cb           | sentiment |         3 | 93.9 ± 0.1 | 83.4 ± 0.2     | 93.7 ± 0.1    |
| PhoBERT-v2 | cb           | topic     |         3 | 88.6 ± 0.3 | 80.6 ± 0.5     | 88.9 ± 0.2    |
| PhoBERT-v2 | focal        | sentiment |         3 | 94.0 ± 0.2 | 82.4 ± 0.8     | 93.6 ± 0.3    |
| PhoBERT-v2 | focal        | topic     |         3 | 88.7 ± 0.2 | 80.4 ± 0.2     | 88.8 ± 0.1    |
| PhoBERT-v2 | logit_adjust | sentiment |         3 | 94.0 ± 0.2 | **83.9 ± 0.4** | 93.8 ± 0.2    |
| PhoBERT-v2 | logit_adjust | topic     |         3 | 89.3 ± 0.7 | 80.6 ± 1.3     | 89.3 ± 0.6    |
| ViSoBERT   | ce           | sentiment |         3 | 92.8 ± 0.0 | 80.2 ± 0.8     | 92.4 ± 0.1    |
| ViSoBERT   | ce           | topic     |         3 | 88.8 ± 0.3 | 79.7 ± 0.2     | 88.7 ± 0.1    |
| ViSoBERT   | cb           | sentiment |         3 | 92.9 ± 0.2 | 81.1 ± 0.2     | 92.6 ± 0.1    |
| ViSoBERT   | cb           | topic     |         3 | 88.0 ± 0.4 | 79.1 ± 0.2     | 88.2 ± 0.1    |
| ViSoBERT   | focal        | sentiment |         3 | 92.7 ± 0.2 | 80.5 ± 0.8     | 92.4 ± 0.2    |
| ViSoBERT   | focal        | topic     |         3 | 88.6 ± 0.1 | 79.9 ± 0.3     | 88.7 ± 0.2    |
| ViSoBERT   | logit_adjust | sentiment |         3 | 92.5 ± 0.1 | 81.3 ± 0.4     | 92.5 ± 0.1    |
| ViSoBERT   | logit_adjust | topic     |         3 | 88.6 ± 0.4 | 79.7 ± 0.2     | 88.7 ± 0.2    |
| XLM-R      | ce           | sentiment |         3 | 93.2 ± 0.4 | 80.8 ± 1.2     | 92.7 ± 0.4    |
| XLM-R      | ce           | topic     |         3 | 89.2 ± 0.0 | 80.2 ± 0.5     | 89.1 ± 0.1    |
| XLM-R      | cb           | sentiment |         3 | 93.2 ± 0.3 | 83.0 ± 0.4     | 93.1 ± 0.3    |
| XLM-R      | cb           | topic     |         3 | 88.8 ± 0.2 | 80.2 ± 0.4     | 88.9 ± 0.1    |
| XLM-R      | focal        | sentiment |         3 | 93.1 ± 0.0 | 81.2 ± 1.0     | 92.7 ± 0.1    |
| XLM-R      | focal        | topic     |         3 | 88.3 ± 0.2 | 78.4 ± 0.4     | 88.4 ± 0.2    |
| XLM-R      | logit_adjust | sentiment |         3 | 93.1 ± 0.4 | 81.2 ± 0.7     | 92.8 ± 0.4    |
| XLM-R      | logit_adjust | topic     |         3 | 88.4 ± 0.6 | 79.7 ± 0.4     | 88.6 ± 0.3    |
