# PROTOCOL — Quy trình thí nghiệm (chốt trước Giai đoạn 1)

> Theo readme_v1.md mục 12.3. Văn bản này mô tả **toàn bộ quy trình đã quyết định
> trước khi nhìn bất kỳ kết quả test nào của Giai đoạn 1/2**. Sau khi chốt (xem
> ngày + `code_hash` bên dưới), **mọi thay đổi** (thêm phương pháp, đổi tham số,
> chạy lại một phần) phải ghi vào mục "Sai khác so với quy trình" ở cuối file
> này, kèm lý do và thời điểm — không được sửa âm thầm các mục phía trên.
>
> **Trạng thái: CHƯA DUYỆT.** Gửi file này cho giảng viên hướng dẫn duyệt
> **trước khi** chạy `python scripts/run_all.py --phase 1`. Sau khi duyệt, ghi
> ngày duyệt vào mục "Phê duyệt" bên dưới.

## 1. Ngày chốt và mã phiên bản code

- **Ngày chốt:** 2026-10-21
- **`code_hash` lúc chốt:** `7144ac7f2f` (SHA-256 10 ký tự của mọi file `.py`
  trong `src/`, `scripts/` và `config/default.yaml` — tính bằng
  `src/utils/hashing.py::compute_code_hash()`, giống hệt giá trị ghi trong
  `env.json` của mỗi run). Kiểm `code_hash` hiện tại bằng:
  ```powershell
  python -c "import sys; sys.path.insert(0,'.'); from src.utils.hashing import compute_code_hash; from src.config import project_root; print(compute_code_hash(project_root()))"
  ```
  Nếu khác `7144ac7f2f` khi bắt đầu Giai đoạn 1, nghĩa là code đã đổi sau khi
  chốt — phải ghi vào "Sai khác so với quy trình" trước khi chạy tiếp.
  (Giá trị cũ `683776b143` đã bị thay vì phát hiện và sửa lỗi resume mất trạng
  thái RNG trên GPU khi kiểm tra lại mục 9 — xem `docs/PROGRESS.md`. Sửa
  trước khi duyệt và trước khi có run Giai đoạn 1 nào, nên không tính là "sai
  khác sau khi chốt".)

## 2. Danh sách phương pháp và tham số (readme_v1.md mục 4.2)

Tất cả phương pháp dùng **chung** siêu tham số huấn luyện (mục 3). Chỉ khác
nhau ở loss hoặc cách lấy mẫu. Tham số riêng của từng phương pháp lấy từ
`config/default.yaml`, **không tinh chỉnh theo dev** (dùng đúng giá trị mặc
định được đề xuất trong tài liệu gốc của từng phương pháp):

| `--loss` | Công thức | Tham số (không tinh chỉnh) |
|---|---|---|
| `ce` | Cross-entropy chuẩn (đối chứng) | — |
| `weighted_ce` | CE có trọng số nghịch tần suất, tính từ train | `w_c = N/(K·n_c)`, chuẩn hoá trung bình = 1 |
| `focal` | Focal loss | `gamma = 2.0` (`config.loss.focal_gamma`), không dùng alpha |
| `cb` | Class-balanced loss (Cui et al., 2019) | `beta = 0.9999` (`config.loss.cb_beta`) |
| `oversample` | `WeightedRandomSampler`, loss vẫn CE | Đơn nhiệm: 1/n nhãn. Đa nhiệm: `max(w_sent, w_topic)`, mỗi vế đã chuẩn hoá trung bình=1 trước khi lấy max |
| `logit_adjust` | Hậu xử lý trên logits đã lưu của run `ce` (không train lại) | `z' = z − τ·log(prior_train)`, dò `τ ∈ [0.0, 2.0]` bước `0.1` theo dev macro-F1 (`scripts/06_posthoc_logit_adjust.py`) |

Baseline cổ điển (TF-IDF + NB/LR/SVM): siêu tham số (C, alpha...) **giữ mặc
định scikit-learn**, không tinh chỉnh theo dev — quyết định có chủ đích, ghi ở
`scripts/03_train_baselines.py` (baseline chỉ để so sánh tương đối, không phải
trọng tâm bài báo).

## 3. Siêu tham số huấn luyện chung (đã chốt ở Giai đoạn 0)

| Tham số | Giá trị | Nguồn |
|---|---|---|
| `learning_rate` | **2e-5** | Chọn ở Giai đoạn 0 (xem mục 4 dưới đây) |
| `batch_size` / `eval_batch_size` | 16 / 32 | `config/default.yaml` |
| `num_epochs` (tối đa) | 10 | `config/default.yaml` |
| `warmup_ratio` | 0.1 | `config/default.yaml` |
| `weight_decay` | 0.01 | `config/default.yaml` |
| `max_grad_norm` | 1.0 | `config/default.yaml` |
| `patience` (early stopping) | 3 epoch không cải thiện dev | `config/default.yaml` |
| `max_length` | 256 | `config/default.yaml`, kiểm tra ở Bước 1: tỷ lệ câu bị cắt ≈ 0% cho cả 3 model |
| `fp16` | bật (tự tắt nếu không có GPU) | `config/default.yaml` |
| `dropout` | 0.2 | `config/default.yaml` |

## 4. Quyết định lr (Giai đoạn 0)

- Thử `lr ∈ {2e-5, 3e-5, 5e-5}` trên `multitask + phobert-v2 + ce`, seed 42,
  chỉ đánh giá trên **dev**.
- Kết quả (dev macro-F1 trung bình cảm xúc+chủ đề): `2e-5` → 0,8455 (tốt nhất,
  `best_epoch`=4, hội tụ nhanh và ổn định nhất); `3e-5` → 0,8439; `5e-5` →
  0,8429 (`best_epoch`=9, kém ổn định hơn).
- **Chọn `lr = 2e-5`**, cố định cho mọi thí nghiệm Giai đoạn 1 và 2. Chi tiết:
  `docs/PROGRESS.md`, mục "Bước 4".

## 5. Số seed

`SEEDS = [42, 43, 44]` cho mọi cấu hình (arch × model × loss) ở cả Giai đoạn 1
và Giai đoạn 2, trừ baseline cổ điển (không có khái niệm seed, `s0` cố định) và
`logit_adjust` (seed kế thừa từ run `ce` nguồn, không train lại nên không có
seed riêng).

## 6. Quy tắc chọn checkpoint

Trong lúc huấn luyện, checkpoint tốt nhất (`best.safetensors`) chọn theo
**macro-F1 trên tập dev**, đánh giá cuối mỗi epoch:

- `--arch sentiment`: macro-F1 cảm xúc trên dev.
- `--arch topic`: macro-F1 chủ đề trên dev.
- `--arch multitask`: **trung bình cộng** hai macro-F1 (cảm xúc, chủ đề) trên dev.

Early stopping: dừng nếu dev không cải thiện sau 3 epoch liên tiếp
(`config.train.patience`). **Không bao giờ** dùng tập test để chọn checkpoint
(mục 12.1 nguyên tắc 2).

## 7. Quy tắc chọn 2 phương pháp cho Giai đoạn 2

Sau khi Giai đoạn 1 chạy xong đủ 3 seed cho `phobert-v2`:

1. Với mỗi phương pháp trong `{weighted_ce, focal, cb, oversample, logit_adjust}`
   (không tính `ce` vì `ce` luôn có mặt mặc định ở Giai đoạn 2, không tính
   baseline TF-IDF vì khác họ mô hình): tính **dev macro-F1 trung bình 3 seed**
   (trung bình của macro-F1 cảm xúc và chủ đề cho `multitask`, vì Giai đoạn 2
   chỉ chạy `arch=multitask`).
2. Chọn **2 phương pháp có dev macro-F1 trung bình cao nhất**. Ghi lại quyết
   định (phương pháp nào, dev macro-F1 bao nhiêu, ngày chọn) vào
   `docs/PROGRESS.md` **và** mục "Sai khác so với quy trình" bên dưới nếu việc
   chọn làm `PHASE2_LOSSES` trong `scripts/run_all.py` khác với dự kiến ban đầu.
3. Cập nhật `PHASE2_LOSSES = ["ce", "<best1>", "<best2>"]` trong
   `scripts/run_all.py`, thay `<best1>`/`<best2>` bằng tên 2 phương pháp đã chọn.
4. **Không bao giờ** dùng kết quả test để chọn 2 phương pháp này, kể cả khi
   `make_tables.py` có in "tốt nhất theo test" — dòng đó chỉ để mô tả.

## 8. Độ đo chính và báo cáo

- **Độ đo chính: macro-F1** (trên test, cho từng nhiệm vụ).
- Báo cáo kèm: accuracy, weighted-F1, F1 từng lớp (đặc biệt lớp Trung lập —
  cảm xúc, và lớp Khác — chủ đề, vì đây là mục tiêu chính của bài báo).
- Kết quả chính báo cáo trên **test đầy đủ**, kèm bảng T9 (test đã loại câu
  trùng với train) để kiểm tra mô hình không "học thuộc" (mục 12.1).
- **Lưu ý khi viết bài:** dev đã được dùng để early-stopping và chọn lựa (lr,
  checkpoint, 2 phương pháp Giai đoạn 2), nên kết quả trên dev **hơi lạc
  quan**. Kết quả chính thức để báo cáo và so sánh là trên **test**.

## 9. Phép kiểm định ý nghĩa thống kê

- So sánh mỗi phương pháp (kể cả `logit_adjust`) với `ce`, **cùng `arch` và
  cùng `model`**, ghép theo seed tương ứng.
- **Paired bootstrap** trên test: 1000 lần lấy mẫu lại (cùng chỉ số mẫu cho cả
  hai phía mỗi lần lấy), gộp qua các seed. Báo cáo: Δ macro-F1 trung bình,
  khoảng tin cậy 95%, p-value (hai phía).
- **McNemar** cho từng seed/nhiệm vụ riêng (nhị thức chính xác nếu số cặp bất
  đồng < 25, ngược lại chi-square hiệu chỉnh liên tục).
- Cài đặt: `scripts/07_significance.py` → `paper_assets/tables/T6_significance.csv`/`.md`.

## 10. Chống rò rỉ — tóm tắt (chi tiết ở readme_v1.md mục 12)

- Train/dev/test giữ nguyên cách chia chính thức UIT-VSFC, không trộn/chia lại.
- Mọi trọng số lớp, sampler, prior (`logit_adjust`), TF-IDF vocabulary chỉ tính
  từ **train**.
- Mỗi run khởi tạo từ trọng số gốc Hugging Face, chạy trong tiến trình riêng
  (`subprocess`), không kế thừa trạng thái từ run khác.
- `config_hash` khoá từng run theo đúng cấu hình; đổi cấu hình phải dùng
  `--force` (xem `src/training/trainer.py::ConfigMismatchError`).
- `scripts/check_leakage.py` chạy trước Giai đoạn 1 (kiểm mục 1-2 của mục 12.4)
  và lại sau Giai đoạn 1, sau Giai đoạn 2 (đủ 8 mục).

## Phê duyệt

| Người duyệt | Ngày duyệt | Ghi chú |
|---|---|---|
| _Vũ Công Minh_ |21/10/2026 | |

## Sai khác so với quy trình

_(Để trống lúc chốt. Mọi thay đổi sau ngày chốt ghi tại đây: ngày, thay đổi gì,
lý do, ai quyết định.)_

| Ngày | Thay đổi | Lý do |
|---|---|---|
| 2026-10-22 | **Sửa quy tắc chọn 2 phương pháp cho Giai đoạn 2 (mục 7).** `logit_adjust` là hậu xử lý trên logits của run `ce` (không train lại) nên KHÔNG tranh 1 trong 2 "suất" phương pháp được chọn — nó LUÔN được áp dụng lên MỌI run `ce` ở Giai đoạn 2 (mọi mô hình: phobert-v2, visobert, xlmr), tự động, không cần chọn. 2 phương pháp **huấn luyện** cho Giai đoạn 2 chọn trong `{weighted_ce, focal, cb, oversample}` (bỏ `logit_adjust` khỏi nhóm ứng viên) theo dev macro-F1 trung bình 3 seed (multitask, phobert-v2): `cb` (0,8452) và `focal` (0,8409) — 2 giá trị cao nhất trong nhóm 4 phương pháp còn lại (`weighted_ce`=0,8393, `oversample`=0,8325). `PHASE2_LOSSES = ["ce", "cb", "focal"]` trong `scripts/run_all.py`. | Lần đầu (Bước 10a, 2026-10-21) hiểu nhầm `logit_adjust` là 1 trong 2 "phương pháp tốt nhất" tranh suất cùng 4 phương pháp huấn luyện khác, dẫn tới chỉ còn 1 suất huấn luyện thật (`cb`) cho Giai đoạn 2 — sai, vì `logit_adjust` không phải `--loss` hợp lệ của `04_train_model.py` (không có trong `LOSS_NAMES`), không thể "huấn luyện" nó; đúng ra nó là một biến thể miễn phí của mọi run `ce` đã có, không chiếm suất chọn phương pháp huấn luyện nào. |
| 2026-10-22 | **Bổ sung mục 9 Phần 8.3 (kiểm định ý nghĩa thống kê):** thêm **approximate randomization ghép cặp** (10.000 hoán vị mức câu, `scripts/07_significance.py`) làm phép kiểm định thứ hai, ĐỘC LẬP với paired bootstrap; thêm **hiệu chỉnh Holm-Bonferroni** qua toàn bộ các dòng so sánh trong bảng T6 (riêng cho từng loại p-value: bootstrap và randomization). | Bootstrap đơn lẻ (resample từng câu) có thể bỏ lỡ khác biệt thật khi hai phương pháp cho dự đoán tương quan cao (chỉ khác nhau ở một nhóm nhỏ câu) vì CI của nó gánh thêm nhiễu do thành phần lớp thay đổi giữa các lần lấy mẫu (nhất là với lớp thiểu số, hỗ trợ thấp); permutation test đo trực tiếp "mức bất thường" của kiểu khác biệt đang quan sát nên nhạy hơn trong trường hợp đó (ví dụ phát hiện `topic/focal` có ý nghĩa thống kê mà bootstrap bỏ lỡ). Hiệu chỉnh đa kiểm định cần thiết vì T6 có nhiều dòng so sánh cùng lúc (~16-20 dòng mỗi lần chạy). |
| 2026-10-22 | **Giai đoạn 2 đã bị chạy SỚM một phần với `PHASE2_LOSSES` CŨ** (`["ce", "cb"]`, trước khi sửa quy tắc mục 7 ở dòng phía trên): `multitask__visobert__ce__s42` đã chạy xong hoàn chỉnh (`STATUS=finished`); `multitask__visobert__ce__s43` đang chạy thì bị ngắt giữa chừng (không phải lỗi hệ thống — ngắt chủ động để sửa `PHASE2_LOSSES`). Cả 2 thư mục (`runs/` và `checkpoints/`) đã bị **xoá hoàn toàn** theo yêu cầu, sau đó **chạy lại toàn bộ Giai đoạn 2 từ đầu** (đủ 18/18 run: `{visobert,xlmr}×{ce,cb,focal}×3 seed`) với `PHASE2_LOSSES=["ce","cb","focal"]` đã sửa. **Cấu hình của các run `ce` (bao gồm ViSoBERT+CE) không hề thay đổi giữa 2 lần** — `PHASE2_LOSSES` chỉ quyết định tập hợp TỔ HỢP (model×loss) nào được đưa vào hàng đợi chạy, không ảnh hưởng tới siêu tham số của bất kỳ run `ce` riêng lẻ nào (`learning_rate`, `batch_size`... lấy từ `config/default.yaml`, không đổi theo `PHASE2_LOSSES`). Vì vậy đây KHÔNG phải trường hợp "kết quả cũ sai phải loại bỏ vì cấu hình khác" — chỉ đơn thuần là chạy lại cho đủ bộ 18 run dưới 1 lần `code_hash` nhất quán (`fb33b008bb`, xem check_leakage mục 4), tránh pha trộn 2 batch chạy ở 2 thời điểm/2 phiên bản `PHASE2_LOSSES` khác nhau trong cùng 1 bộ kết quả báo cáo. | Minh bạch hoá lý do có khoảng trống thời gian giữa lúc sửa mục 7 và lúc Giai đoạn 2 "chính thức" bắt đầu, tránh hiểu nhầm là có 2 bộ kết quả Giai đoạn 2 khác nhau đang tồn tại song song. |
| 2026-10-30 | **Phát hiện và sửa lỗi tokenizer của ViSoBERT.** Chẩn đoán (nhiều vòng: chuẩn hoá Unicode NFC/NFD, kích thước từ vựng, cuối cùng đối chiếu trực tiếp với `SentencePieceProcessor` gốc) cho thấy `transformers` (phiên bản 5.20.1) **tự chuyển đổi SAI** tokenizer của `uitnlp/visobert`: repo này chỉ có file SentencePiece gốc kiểu **BPE** (`sentencepiece.bpe.model`), KHÔNG có sẵn `tokenizer.json` như `FacebookAI/xlm-roberta-base`, nên `AutoTokenizer` phải tự suy luận cách chuyển SentencePiece-BPE sang fast tokenizer — quá trình này bị lỗi, làm câu bị tách vụn hơn nhiều so với đúng (24,16 so với 14,48 token/câu trên tập train) và tăng mạnh loss MLM của chính mô hình `uitnlp/visobert` khi che ngẫu nhiên 15% token (6,0492 so với 1,4742, giảm 75,6% khi dùng tokenizer đúng). Đã thêm mô hình mới **`visobert-spm`** vào `config/default.yaml` (cùng `pretrained_name: uitnlp/visobert`, cùng `use_segmentation: false`, **chỉ khác** `tokenizer_backend: "sentencepiece"`): tokenize trực tiếp bằng `SentencePieceProcessor` gốc (tải qua `huggingface_hub`), tra id từng mảnh bằng `convert_tokens_to_ids` của `transformers` (không tự suy +1), kiểm chứng bằng `scripts/10_verify_visobert_spm.py` (0/15.000 mảnh lệch id; `"giảng viên"` → `['▁giảng','▁viên']`; 20/20 câu giải mã ngược khớp; loss MLM giảm 75,6% như trên). **KHÔNG sửa** `src/training/`, `src/models/`, `04_train_model.py` — cache tokenize mới (`tokenizer_backend=sentencepiece`) trả về đúng định dạng tensor cũ nên pipeline huấn luyện/đánh giá không cần đổi gì. Đã chạy lại đủ **9 run thật** (`multitask × {ce, cb, focal} × 3 seed`) cho `visobert-spm` (giữ nguyên `PHASE2_LOSSES=["ce","cb","focal"]`, chỉ đổi `PHASE2_MODELS` thành `["visobert-spm","xlmr"]`). **`visobert` cũ (9 run thật + 3 run ảo `logit_adjust`) được GIỮ NGUYÊN, không xoá**, dùng làm đối chứng ở bảng phụ T10 (`paper_assets/tables/T10_visobert_tokenizer_fix.*`) — so trực tiếp tokenizer lỗi (cũ) với tokenizer đã sửa. Mọi bảng/hình **chính** (T4b, T5, T6 và họ Holm-Bonferroni, F9, F10) từ nay dùng `visobert-spm`, hiển thị tên "ViSoBERT"; `visobert` cũ không còn xuất hiện ở các bảng/hình chính. `check_leakage.py` coi `visobert-spm` là nhóm **"Giai đoạn 2b"** riêng (tách khỏi "Giai đoạn 2" visobert/xlmr cũ) vì khác biệt hợp lệ DUY NHẤT giữa `visobert` và `visobert-spm` là `tokenizer_backend` (trường này không nằm trong `config.yaml` của run nên không bị mục 3 coi là "sai khác tham số huấn luyện"; đã thêm đối chiếu riêng ở cuối mục 3 để xác nhận model registry CHỈ khác ở đúng trường này). | ViSoBERT kém hẳn PhoBERT-v2/XLM-R ở Giai đoạn 2 một phần KHÔNG phải do bản chất mô hình mà do lỗi hạ tầng tokenize — nếu không sửa, phần so sánh 3 mô hình trong bài báo sẽ đưa ra kết luận sai về ViSoBERT. Giữ lại `visobert` cũ làm đối chứng (thay vì xoá) để có bằng chứng định lượng (T10) cho phần thảo luận về mức độ ảnh hưởng của lỗi tokenizer, đúng tinh thần minh bạch hoá mọi sai khác so với quy trình đã chốt. |
