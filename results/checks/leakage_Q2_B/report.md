# Báo cáo chống rò rỉ dữ liệu
Sinh lúc: 2026-11-28T23:43:58.463386+00:00  
runs_dir: `<PROJECT_ROOT>\runs`  
code_hash: `00228e6fd5`  
**Trạng thái tổng quát: CẢNH BÁO**

## 1. Số câu mỗi tập khớp số liệu công bố UIT-VSFC — OK
- Khớp: train=11426, dev=1583, test=3166.

## 2. Số câu trùng train-dev / train-test (chính xác & chuẩn hoá mạnh) — OK
- train_dev [exact]: 0 cặp, 0 câu trùng, 0 cặp khác nhãn.
- train_dev [strong_normalized]: 30 cặp, 27 câu trùng, 1 cặp khác nhãn.
- train_test [exact]: 0 cặp, 0 câu trùng, 0 cặp khác nhãn.
- train_test [strong_normalized]: 49 cặp, 46 câu trùng, 2 cặp khác nhãn.
- test_overlap_ids.json có 46 câu test trùng với train (dùng cho bảng T9).

## 3. So sánh công bằng: run cùng giai đoạn chỉ khác arch/model/loss/seed — OK
- Giai đoạn 1 (phobert-v2): 90 run, mọi tham số (ngoài arch/model/loss/seed) giống hệt nhau.
- Giai đoạn 2 (visobert/xlmr): 32 run, mọi tham số (ngoài arch/model/loss/seed) giống hệt nhau.
- Giai đoạn 2b (visobert-spm, tokenizer đã sửa): 20 run, mọi tham số (ngoài arch/model/loss/seed) giống hệt nhau.
- Giai đoạn 1 vs Giai đoạn 2: đối chiếu multitask__phobert-v2__cb__s42 với 24 run Giai đoạn 2 - mọi tham số (ngoài model/loss/seed) giống hệt nhau.
- Giai đoạn 2 vs Giai đoạn 2b: đối chiếu multitask__visobert__cb__s42 với 15 run - mọi tham số huấn luyện (ngoài model/loss/seed) giống hệt nhau.
- Model registry: 'visobert' (tokenizer_backend='transformers') và 'visobert-spm' (tokenizer_backend='sentencepiece') CHỈ khác ở tokenizer_backend, mọi trường khác (pretrained_name, use_segmentation) giống hệt nhau.

## 4. Đồng nhất phiên bản code (code_hash) trong mỗi giai đoạn — CẢNH BÁO
- Giai đoạn 1 (phobert-v2): code_hash=7144ac7f2f ở 45 run: ['multitask__phobert-v2__cb__s42', 'multitask__phobert-v2__cb__s43', 'multitask__phobert-v2__cb__s44', 'multitask__phobert-v2__ce__s42', 'multitask__phobert-v2__ce__s43']...
- Giai đoạn 1 (phobert-v2): code_hash=00228e6fd5 ở 30 run: ['multitask__phobert-v2__cb__s45', 'multitask__phobert-v2__cb__s46', 'multitask__phobert-v2__ce__s45', 'multitask__phobert-v2__ce__s46', 'multitask__phobert-v2__focal__s45']...
- Giai đoạn 2 (visobert/xlmr): code_hash=fb33b008bb ở 18 run: ['multitask__visobert__cb__s42', 'multitask__visobert__cb__s43', 'multitask__visobert__cb__s44', 'multitask__visobert__ce__s42', 'multitask__visobert__ce__s43']...
- Giai đoạn 2 (visobert/xlmr): code_hash=00228e6fd5 ở 6 run: ['multitask__xlmr__cb__s45', 'multitask__xlmr__cb__s46', 'multitask__xlmr__ce__s45', 'multitask__xlmr__ce__s46', 'multitask__xlmr__focal__s45']...
- Giai đoạn 2b (visobert-spm, tokenizer đã sửa): code_hash=bd3b44b357 ở 9 run: ['multitask__visobert-spm__cb__s42', 'multitask__visobert-spm__cb__s43', 'multitask__visobert-spm__cb__s44', 'multitask__visobert-spm__ce__s42', 'multitask__visobert-spm__ce__s43']...
- Giai đoạn 2b (visobert-spm, tokenizer đã sửa): code_hash=00228e6fd5 ở 6 run: ['multitask__visobert-spm__cb__s45', 'multitask__visobert-spm__cb__s46', 'multitask__visobert-spm__ce__s45', 'multitask__visobert-spm__ce__s46', 'multitask__visobert-spm__focal__s45']...

## 5. Trọng số lớp ghi trong train.log khớp giá trị tính lại từ train — OK
- Đã đối chiếu 66 cặp (run, nhiệm vụ) weighted_ce/cb - khớp giá trị tính lại.

## 6. Mọi run khởi tạo từ trọng số gốc trên Hugging Face — OK
- 142 run đều có init_source khớp pretrained_name đăng ký trong config.models.

## 7. Số dòng predictions_test.csv đúng kích thước test, cùng thứ tự idx — OK
- 148 run (kể cả baseline) có predictions_test.csv đúng 3166 dòng, đúng thứ tự idx.

## 8. Không có run _debug hay run chưa finished trong paper_assets/ — OK
- Toàn bộ 78 run_name trong paper_assets/ đều là run finished trong runs/ thật.

## 9. Accuracy/macro-F1 tính lại từ predictions_test.csv khớp metrics_test.json — OK
- Đã tính lại accuracy/macro-F1 cho 230 cặp (run, nhiệm vụ) (kể cả baseline, logit_adjust) - khớp metrics_test.json trong sai số 1e-6.

## 10. Tập con train (bản sửa) chỉ gồm câu train, không chứa câu dev/test — OK
- sentiment__phobert-v2__ce__s42__minfrac0.25: 11083 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (77 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s42__minfrac0.5: 11197 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (77 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s42__us1to1: 1374 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (10 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s42__us3to1: 3206 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (18 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s43__minfrac0.25: 11083 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (77 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s43__minfrac0.5: 11197 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (77 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s43__us1to1: 1374 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (10 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s43__us3to1: 3206 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (18 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s44__minfrac0.25: 11083 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (77 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s44__minfrac0.5: 11197 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (77 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s44__us1to1: 1374 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (10 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- sentiment__phobert-v2__ce__s44__us3to1: 3206 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (18 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s42__minfrac0.25: 11005 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (76 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s42__minfrac0.5: 11145 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (77 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s42__us1to1: 2183 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (10 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s42__us3to1: 4431 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (23 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s43__minfrac0.25: 11005 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (76 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s43__minfrac0.5: 11145 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (77 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s43__us1to1: 2183 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (10 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s43__us3to1: 4431 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (23 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s44__minfrac0.25: 11005 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (76 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s44__minfrac0.5: 11145 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (77 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s44__us1to1: 2183 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (10 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
- topic__phobert-v2__ce__s44__us3to1: 4431 câu train hợp lệ, phân bố khớp config, 0 câu trùng chính xác dev/test (23 câu trùng sau chuẩn hoá mạnh - vốn có trong train, xem mục 2).
