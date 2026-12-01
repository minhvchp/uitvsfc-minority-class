# REVISION_RESULTS: kết quả thí nghiệm bổ sung cho bản sửa TNU JST #17621

Cập nhật 2026-12-01. Quy trình được chốt trong `docs/PROTOCOL_REVISION.md` (SHA-256 a78935d7…420e5) trước khi chạy bất kỳ run mới nào; mọi sai khác so với quy trình được ghi trong mục "Nhật ký sau khi chốt" của file đó. Bảng và hình nằm trong `paper_assets/revision/`. Điểm % trên test, mean ± SD với ddof = 1. Các kiểm định ghi "ngoài Holm" dùng p không hiệu chỉnh.

**Từ bản này, mọi kết quả chính (T11, T12, T13, T15, T19, T20b) chỉ dùng run trên RTX 3090, seed 42–46** (Sai khác 2026-11-30 22:33, quy tắc chốt trước Q5): seed 42–44 là run `__hw3090`, seed 45–46 là run hiện có. Bản cũ trộn hai máy được giữ thành `*_mixed` để đối chiếu. Run RTX 4060 chỉ còn dùng cho T17 (phần cứng) và T18 (lịch sử chọn phương pháp). Bộ câu gán nhãn đợt 1 đã chọn từ run 4060 và giữ nguyên.

## 1. Đã chạy

- **111 run Q1–Q3** (code_hash `00228e6fd5`), **14 run Q4** (`1d71ffefb5`) và **47 run Q5** (`7592079afa`). Tất cả `finished` và đều chạy trên RTX 3090 (`R4_run_inventory*.csv`). Ba code_hash chỉ khác nhau ở script phân tích và hàng đợi; mã huấn luyện giống hệt (kiểm ngày 2026-11-30 22:50).
- **26 cấu hình chính × 5 seed = 130 run, tất cả trên RTX 3090**, cộng thêm TF-IDF chạy trên CPU. ViSoBERT bản tokenizer lỗi chỉ có run trên 4060 nên chỉ còn ở bản `*_mixed`.
- **Không rò rỉ dữ liệu.** `check_leakage` đạt mọi mục. Cảnh báo ở mục 4 (một số run cũ có code_hash khác) đã được dự kiến.
- **Bản `mixed` tái lập đúng từng byte** T11, T12, T13, T15, T19 và các file T_sig cũ, nên phần thay code không làm thay đổi kết quả cũ. 07b chạy với 3 seed vẫn khớp T6 cũ (0 ô lệch).

## 2. Phần cứng (T17, T17b, T17c)

- **Huấn luyện lại cùng seed, cùng config trên máy khác thì kết quả thay đổi.** Nạp checkpoint cũ rồi dự đoán lại trên máy mới thì giống hệt (0 câu khác), nên sai khác sinh ra ở khâu huấn luyện.
- **T17c so đủ 21 cấu hình huấn luyện × seed 42–44 (63 cặp cùng seed, 4060 so với 3090).** Mỗi lần đổi máy làm kết quả xê dịch khoảng bằng một lần đổi seed:
  - |Δ| macro-F1 trung bình 0.80 / 1.00 điểm (sentiment / topic), trong khi SD giữa các seed là 0.84 / 0.75; cao nhất 2.95.
  - |Δ| F1 lớp thiểu số trung bình 2.3 / 2.6 điểm, SD giữa các seed 2.4 / 2.0.
  - 2.7% / 5.2% số câu test có dự đoán khác nhau giữa hai máy.
- **Không có độ lệch hệ thống theo máy.** Δ (3090 − 4060) trung bình theo cấu hình:
  - macro-F1: +0.06 (Wilcoxon p 0.71) / +0.17 (p 0.60);
  - F1 thiểu số: +0.31 (p 0.46) / +0.76 (p 0.25).

  Trong phân rã phương pháp × seed × máy, thành phần "máy" bằng 0 ở 11/16 dòng (cao nhất 9%). Phần dư theo từng run chiếm 55–88%.
- **Đổi so với bản trước.** Bản trước ghi "F1 Other cao hơn khoảng +2.3 điểm trên 3090". Con số đó chỉ dựa trên 4 cấu hình (T17b). Khi xét đủ 21 cấu hình, nó còn +0.76 và không có ý nghĩa thống kê, nên **câu đó bị lật**.

## 3. Các số chính, toàn RTX 3090 (T11, T12, T13)

| PhoBERT-v2 đa nhiệm, 5 seed | CE | WCE | Focal | CB | Oversample | Logit adj. |
|---|---|---|---|---|---|---|
| Sentiment macro-F1 | 82.66 ± 0.80 | 83.08 ± 0.96 | 82.43 ± 0.62 | 83.20 ± 1.03 | 82.91 ± 0.63 | 83.04 ± 0.72 |
| Neutral F1 | 56.74 ± 2.11 | 58.24 ± 2.45 | 56.23 ± 1.87 | 58.33 ± 2.52 | 57.99 ± 1.32 | 58.20 ± 1.89 |
| Topic macro-F1 | 80.67 ± 1.37 | 80.95 ± 0.79 | 81.00 ± 0.87 | 80.58 ± 1.03 | 79.86 ± 0.76 | 80.62 ± 1.50 |
| Other F1 | 56.82 ± 3.37 | 58.62 ± 1.40 | 57.64 ± 2.44 | 57.22 ± 2.52 | 54.70 ± 1.61 | 57.25 ± 2.90 |

- **XLM-R đa nhiệm** (CE / CB / Focal / Logit adj.):
  - sentiment 81.61 ± 0.68 / 81.73 ± 0.65 / 81.82 ± 0.46 / 82.40 ± 0.81;
  - topic 79.31 ± 0.75 / 79.29 ± 0.76 / 79.07 ± 0.93 / 79.51 ± 0.72.
- **ViSoBERT-spm:** sentiment 80.61–81.41, topic 79.19–79.57.
- **Kiểm định (m = 32 mỗi họ, Holm riêng):** sau Holm còn **0/32 ở cả hai họ** (macro-F1 và F1 lớp thiểu số). p thô < 0.05 ở 5/32 (macro-F1) và 3/32 (F1 thiểu số). Bootstrap phân cấp: 0/32. p Holm nhỏ nhất là PhoBERT đơn nhiệm topic CB (macro-F1 +0.94, Holm 0.14; F1 Other +3.25, Holm 0.086).
- **T13 (6 phương pháp, 5 seed):**
  - σ²_method/σ²_seed lần lượt 0 / 0 / 0 / 0.05 (MT-sentiment / MT-topic / ST-sentiment / ST-topic); ANOVA p ≥ 0.31.
  - Biến động seed trung bình lớn hơn chênh giữa các phương pháp ở **4/4 setting**.

## 4. Các kết luận của bản thảo cũ

| Kết luận cũ (3 seed) | Toàn 3090, 5 seed | Trạng thái |
|---|---|---|
| **3 kết quả còn ý nghĩa sau Holm** | Cả 3 hết ý nghĩa: XLM-R CB sentiment +2.12 → +0.13, PhoBERT đơn nhiệm focal topic +1.28 → +0.09, XLM-R focal topic −1.78 → −0.24; Holm đều 1.00 | **Bị lật 3/3** (bản lẫn máy: 2/3) |
| **CB làm XLM-R ổn định** | SD CE 0.68 so với CB 0.65 (sentiment), F-test p 0.95 | **Bị lật** |
| **Neutral F1 ≤ 61%** | Trung bình 5 seed cao nhất 58.39. Theo từng run: 5/100 run > 61% (cao nhất 62.99) | Chỉ đứng nếu viết "trung bình theo seed" |
| **"Biến động seed > chênh phương pháp"** | T13 đứng ở 4/4 setting, σ²_method ≈ 0. Phân rã 3 yếu tố, 5 phương pháp, 2 máy (T17c): phần phương pháp ở MT-sentiment là 12% (p_F 0.16). Bản 3 phương pháp (T17b) cho 43%. Với 3 seed tính riêng từng máy, phép so khoảng vẫn sát ngưỡng (MT-sentiment trên 3090: 1.37 so với 1.42) | **Đứng**, nếu diễn đạt là "không phát hiện hiệu ứng phương pháp" (σ², ANOVA), không dựa vào phép so khoảng ở 3 seed |

## 5. Kết luận nào đổi so với bản lẫn máy

| Nội dung | Lẫn máy (`*_mixed`) | Toàn 3090 | Đổi? |
|---|---|---|---|
| Holm, họ macro-F1 | 1/32: XLM-R focal topic −1.35 (Holm 0.016) | 0/32: cùng dòng còn −0.24 (Holm 1.00) | **Đổi**: mất kết quả duy nhất còn lại |
| Holm, họ F1 thiểu số; bootstrap phân cấp | 0/32; 0/32 | 0/32; 0/32 | Không |
| Dòng có p thô < 0.05 | macro 4, thiểu số 3 | macro 5, thiểu số 3 | Phần lớn là dòng khác: chỉ chung 2/5 và 1/3 |
| Dấu của Δ so với CE | | đổi dấu ở 11/32 dòng mỗi họ | **Đổi** (Δ nhỏ, cỡ nhiễu) |
| Phương pháp tốt nhất theo trung bình (T11c) | | đổi ở 6/8 ô model × setting × task | **Đổi** |
| T13, MT-sentiment | σ²_method/σ²_seed 0.27, ANOVA p 0.07 | 0, p 0.67 | **Đổi**: "không vững" → đứng |
| Lệch hệ thống theo máy ở F1 Other | +2.3 (T17b, 4 cấu hình) | +0.76, p 0.25 (T17c, 21 cấu hình) | **Đổi**: bị lật |
| γ/β (T15), khan hiếm (T16b), loại câu trùng (T19), độ nhạy đợt 2 (T20b), CB/XLM-R, Neutral ≤ 61% | | như bản lẫn máy | Không |

Ý nghĩa: trên cùng một máy, không còn khác biệt nào giữa các phương pháp đứng được sau hiệu chỉnh. Thứ hạng giữa các phương pháp đổi chỗ khi chỉ thay ba seed, nên mọi thứ hạng trong bảng chính đều nằm trong vùng nhiễu.

## 6. Dò lr, γ/β, mất cân bằng và khan hiếm

- **lr (T14; lựa chọn không đổi).** Chọn được 1e-5 cho cả XLM-R (dev 83.43 so với 81.71) và ViSoBERT-spm (81.79 so với 81.57). Run 2e-5 huấn luyện lại trên 3090 (dòng tham khảo) cho kết quả khác nhau giữa hai mô hình:
  - XLM-R: dev 83.35, nên phần lớn mức chênh là do phần cứng.
  - ViSoBERT-spm (dòng mới từ Q5): dev 81.29, vẫn thấp hơn 1e-5, nên lựa chọn lr của ViSoBERT-spm không do máy.

  Hiệu ứng CB − CE đổi chiều theo lr → **không vững**.
- **γ/β (T15 toàn 3090, T15b).** Chọn trên dev vẫn ra **γ = 1, β = 0.999**, như bản lẫn máy. Các giá trị trên dev cách nhau ≤ 0.18 điểm (focal) và ≤ 0.09 điểm (CB).
  - So với CE (5 seed, cùng 3090): CB β = 0.999 cho sentiment +0.89 (p_rand 0.039, p_hier 0.20) và Neutral +2.45 (p_rand 0.037, p_hier 0.21). Các dòng macro-F1 còn lại có |Δ| ≤ 0.51.
  - → Chỉnh γ/β không tốt hơn mặc định. CB có lợi thế nhỏ ở sentiment, nhưng lợi thế này không đứng khi tính cả biến động seed.
- **Khan hiếm và mất cân bằng (T16b, F12; cùng 3090, mốc so sánh là train đầy đủ; không đổi).**
  - Giảm lớp thiểu số còn 50% / 25%: F1 Neutral −2.8 / −10.8, F1 Other −5.4 / −14.5.
  - Cân bằng tỉ lệ 1:1: F1 thiểu số −1.8 / −6.4. Tỉ lệ 3:1 giúp topic: **bị lật** (−1.0 ± 1.4).
  - → **Số lượng tuyệt đối của lớp thiểu số quan trọng hơn tỉ lệ.**
- **T18, T19.** T18 (lịch sử chọn phương pháp, dùng run lẫn máy): phương pháp tốt nhất trên dev đứng hạng 1–3 trên test. T19 (toàn 3090): bỏ 46 + 7 câu trùng làm macro-F1 giảm 0.06–0.43 điểm; không kết luận nào đổi.

## 7. Gán nhãn lại (T20, T20b, T20c, F11)

**Đợt 1 (122 dòng / 116 câu, không ngẫu nhiên; không đổi).**
- **Phiếu chính thức** là phiếu A lưu 04/11 lúc 17:09 UTC (Sai khác 2026-11-29 15:01).
- κ sentiment 0.625, κ topic 0.324.
- Neutral sai: 9 giữ nhãn gốc / 22 đồng thuận khác nhãn gốc / 14 bất đồng. Other sai: 6 / 9 / 22. Mọi nhãn đồng thuận khác nhãn gốc (22/22 và 9/9) đều trùng với dự đoán của mô hình.
- 11 chỉ số MISMATCH so với giá trị kỳ vọng ở R2.8, vì giá trị kỳ vọng được tính từ bản 15:12 UTC (bản đó khớp 28/28).
- T20c: hai bản phiếu chỉ khác nhau ở 5 nhãn (STT 58 bỏ trống và 4 nhãn chủ đề). **Không kết luận nào của đợt 1 phụ thuộc vào việc chọn bản.**

**Đợt 2 (180 câu ngẫu nhiên phân tầng + 10 câu lặp).** Chạy ngày 2026-11-30 lúc 22:18 bằng `R4_relabel2.ps1`, sau khi có đủ 2 phiếu.
- **Mức đồng thuận:** κ sentiment 0.674, κ topic 0.703 (đồng thuận thô 78.3% / 80.0%).
- **Ước lượng cho toàn test, có trọng số tầng:**
  - nhãn đồng thuận khác nhãn gốc: sentiment **11.4% [5.2; 19.3]**, topic **9.7% [4.5; 16.4]**;
  - hai người bất đồng: 13.3% / 9.1%.
- **Độ ổn định theo thời gian** (10 câu lặp, so với đợt 1): người A giữ nguyên nhãn 8/10 (sentiment) và 7/10 (topic); người B 6/10 và 9/10.
- **Độ nhạy (T20b, toàn 3090, 5 seed, chỉ tính trên 180 câu):** chấm bằng nhãn đồng thuận thay nhãn gốc (câu bất đồng giữ nhãn gốc).
  - macro-F1 đổi −6.3 đến −11.3 điểm ở sentiment (TB −8.6) và +4.9 đến +10.5 điểm ở topic (TB +7.6); F1 lớp thiểu số đổi 19–33 điểm.
  - Phương pháp tốt nhất đổi ở 6/8 ô.
  - Bản lẫn máy cho −8.4 / +7.7, nên kết luận không đổi.
- **Kiểm tra độ vững với người gán thứ ba C (T20d).** C không có trong protocol gốc (Sai khác 2026-12-01 07:57); phiếu C được lưu lần cuối trước khi chạy phân tích đợt 2. Phân tích chính vẫn là A + B.
  - Fleiss κ (3 người): **0.646 / 0.646** (sentiment / topic). κ C–A 0.633 / 0.622 và C–B 0.632 / 0.619, thấp hơn A–B (0.674 / 0.703) một chút.
  - Tỉ lệ nhãn gốc được đa số 2/3 xác nhận (trọng số tầng): Tích cực 93.9%, Tiêu cực 68.8%, **Trung lập 66.6%**; Giảng viên 94.2%, CSVC 97.2%, CTĐT 62.7%, **Khác 43.0%**. Cả 7/7 giá trị khớp giá trị đối chiếu.
  - Trên toàn test (trọng số tầng), nhãn đa số khác nhãn gốc ở 16.3% (sentiment) và 13.4% (topic). Con số này cao hơn ước lượng của A + B (11.4% / 9.7%), vì ý kiến của C phân xử phần lớn các câu A và B bất đồng.
  - → Sai nhãn tập trung ở hai lớp thiểu số, Trung lập và Khác. Kết luận của A + B đứng, và ước lượng của A + B (khoảng 10%) là cận dưới.
- → **Khoảng 10% nhãn test có thể sai.** Ảnh hưởng của nhãn lên điểm số lớn hơn nhiều so với chênh lệch giữa các phương pháp (≤ 1.1 điểm macro-F1).

## 8. Lệnh tái lập

Chạy từ thư mục gốc project (`.\.venv\Scripts\python.exe`):

```powershell
python scripts\07b_significance_revision.py      # T_sig_*_s42-46_hw3090.csv (mặc định --hardware 3090)
python scripts\12_variance_decomposition.py      # T13_variance_s42-46_hw3090.csv
python scripts\08c_relabel_analysis.py --round 2 # relabel2_sensitivity.csv (3090) + _mixed.csv
python scripts\14_revision_tables.py             # mọi bảng; T11, T12, T13, T15, T19 toàn 3090 (+ T11c)
python scripts\18_hw_controlled_tables.py        # T15b, T16b, T17b, T17c
python scripts\15_revision_figures.py            # F11, F12
python scripts\16_pack_revision.py               # revision_results.zip
```

Để tạo bản lẫn máy, thêm `--hardware mixed` vào 07b, 12 và 14 (khi đó 14 ghi ra `*_mixed`). 07b `--hardware mixed --seeds 42 43 44` tái lập T6 cũ.
