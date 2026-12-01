# T2. Siêu tham số dùng chung và môi trường

| nhóm           | tên                       | giá trị                                         |
|:---------------|:--------------------------|:------------------------------------------------|
| hyperparameter | learning_rate             | 2e-05                                           |
| hyperparameter | batch_size                | 16                                              |
| hyperparameter | eval_batch_size           | 32                                              |
| hyperparameter | num_epochs (tối đa)       | 10                                              |
| hyperparameter | warmup_ratio              | 0.1                                             |
| hyperparameter | weight_decay              | 0.01                                            |
| hyperparameter | max_grad_norm             | 1.0                                             |
| hyperparameter | dropout                   | 0.2                                             |
| hyperparameter | patience (early stopping) | 3                                               |
| hyperparameter | max_length                | 256                                             |
| hyperparameter | fp16                      | True                                            |
| hyperparameter | scheduler                 | linear warmup (get_linear_schedule_with_warmup) |
| hyperparameter | seeds                     | 42, 43, 44                                      |
| hyperparameter | focal_gamma               | 2.0                                             |
| hyperparameter | cb_beta                   | 0.9999                                          |
| môi trường     | python                    | 3.12.10                                         |
| môi trường     | torch                     | 2.14.1+cu130                                    |
| môi trường     | transformers              | 5.20.1                                          |
| môi trường     | GPU                       | NVIDIA GeForce RTX 4060 Laptop GPU              |
| môi trường     | VRAM (GB)                 | 8.0                                             |
| môi trường     | OS                        | Windows-11-10.0.26200-SP0                       |
