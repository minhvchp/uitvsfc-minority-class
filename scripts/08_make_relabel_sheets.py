"""Sinh bộ phiếu gán nhãn lại (mù) cho lớp Trung lập/Khác, theo yêu cầu bổ sung
(không nằm trong readme_v1.md gốc) - phục vụ đối chiếu xem các câu "khó" (bị mọi
phương pháp/seed đoán sai) có thực sự là lỗi mô hình hay là lỗi/mơ hồ trong nhãn
gốc.

Đọc danh sách "bị mọi phương pháp x mọi seed đoán sai" từ
paper_assets/error_analysis/{task}_{slug}_sai_moi_phuong_phap_moi_seed.csv (do
scripts/make_tables.py sinh - chạy script đó trước). Với mỗi lớp (Trung lập,
Khác), lấy thêm 20 câu "đối chứng" - CE đoán ĐÚNG ở cả 3 seed - chọn ngẫu nhiên
(seed cố định 12345).

Ghi vào paper_assets/relabel/:
    relabel_annotator_A.xlsx, relabel_annotator_B.xlsx  - phiếu MÙ, giống nhau,
        không có nhãn gốc/dự đoán/nhóm, có sheet "Hướng dẫn".
    relabel_key.xlsx                                     - chỉ thầy xem, có đủ
        nhãn gốc + nhãn mô hình dự đoán nhiều nhất qua 18 tổ hợp (6 phương pháp
        x 3 seed) + cột trống "loại lỗi" để điền sau.

Cách chạy:
    python scripts/08_make_relabel_sheets.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from src.config import project_root
from src.evaluation.aggregate import discover_runs
from src.training.losses import LOSS_NAMES
from src.utils.logging_utils import get_logger

logger = get_logger("make_relabel_sheets")

RNG_SEED = 12345
N_CONTROL = 20
MAIN_MODEL = "phobert-v2"
METHODS = list(LOSS_NAMES) + ["logit_adjust"]  # 6 phương pháp
SEEDS = [42, 43, 44]

SENTIMENT_LABELS = ["Tiêu cực", "Trung lập", "Tích cực"]
TOPIC_LABELS = ["Giảng viên", "Chương trình đào tạo - môn học", "Cơ sở vật chất", "Khác"]

LABEL_DEFS = [
    ("Tiêu cực (cảm xúc)", "Câu thể hiện thái độ không hài lòng, phàn nàn, chê, chỉ trích."),
    ("Trung lập (cảm xúc)", "Câu không thể hiện rõ cảm xúc tích cực hay tiêu cực - mô tả/thông báo khách quan, trung tính."),
    ("Tích cực (cảm xúc)", "Câu thể hiện thái độ hài lòng, khen, đánh giá tốt."),
    ("Giảng viên (chủ đề)", "Câu nói về giảng viên: cách dạy, thái độ, chuyên môn, phong cách giảng dạy."),
    ("Chương trình đào tạo - môn học (chủ đề)", "Câu nói về nội dung môn học, chương trình đào tạo, giáo trình, bài tập, khối lượng kiến thức."),
    ("Cơ sở vật chất (chủ đề)", "Câu nói về phòng học, trang thiết bị, cơ sở vật chất phục vụ học tập."),
    ("Khác (chủ đề)", "Câu không thuộc 3 nhóm chủ đề trên (ví dụ: thủ tục hành chính, học phí, hoặc không rõ chủ đề)."),
]


def _label_idx_map(names: list[str]) -> dict[str, int]:
    return {name: i for i, name in enumerate(names)}


def load_all_predictions(runs_dir: Path, task: str) -> dict[tuple[str, int], pd.Series]:
    """Nạp 1 LẦN (idx -> pred_<task>) cho cả 6 phương pháp x 3 seed (18 run)."""
    frames: dict[tuple[str, int], pd.Series] = {}
    for method in METHODS:
        for seed in SEEDS:
            run_dir = runs_dir / f"multitask__{MAIN_MODEL}__{method}__s{seed}"
            pred_path = run_dir / "predictions_test.csv"
            if not pred_path.exists():
                continue
            df = pd.read_csv(pred_path, usecols=["idx", f"pred_{task}"])
            frames[(method, seed)] = df.set_index("idx")[f"pred_{task}"]
    return frames


def majority_predicted_label(frames: dict[tuple[str, int], pd.Series], idx: int, label_names: list[str]) -> str:
    """Nhãn mô hình dự đoán NHIỀU NHẤT cho câu `idx`, qua 6 phương pháp x 3 seed đã nạp sẵn."""
    votes = [label_names[int(s.loc[idx])] for s in frames.values() if idx in s.index]
    if not votes:
        return "—"
    return Counter(votes).most_common(1)[0][0]


def build_control_group(root: Path, runs_dir: Path, task: str, label: str, label_names: list[str], n: int, rng) -> pd.DataFrame:
    """n câu NGẪU NHIÊN thuộc `label` mà CE đoán ĐÚNG ở CẢ 3 seed (arch=multitask)."""
    label_idx = label_names.index(label)
    frames = {}
    for seed in SEEDS:
        run_dir = runs_dir / f"multitask__{MAIN_MODEL}__ce__s{seed}"
        pred_path = run_dir / "predictions_test.csv"
        if not pred_path.exists():
            return pd.DataFrame(columns=["idx", "sentence"])
        df = pd.read_csv(pred_path)
        frames[seed] = df.set_index("idx")[[f"true_{task}", f"pred_{task}", "sentence"]]

    ref = frames[SEEDS[0]]
    candidate_idx = ref.index[ref[f"true_{task}"] == label_idx].tolist()
    always_correct = []
    for idx in candidate_idx:
        ok = all(frames[s].loc[idx, f"true_{task}"] == frames[s].loc[idx, f"pred_{task}"] for s in SEEDS if idx in frames[s].index)
        present_all = all(idx in frames[s].index for s in SEEDS)
        if ok and present_all:
            always_correct.append(idx)
    chosen = sorted(rng.choice(always_correct, size=min(n, len(always_correct)), replace=False).tolist())
    rows = [{"idx": i, "sentence": ref.loc[i, "sentence"]} for i in chosen]
    return pd.DataFrame(rows)


def main():
    root = project_root()
    runs_dir = root / "runs"
    err_dir = root / "paper_assets" / "error_analysis"
    out_dir = root / "paper_assets" / "relabel"
    out_dir.mkdir(parents=True, exist_ok=True)

    wrong_sentiment_path = err_dir / "sentiment_trung_lap_sai_moi_phuong_phap_moi_seed.csv"
    wrong_topic_path = err_dir / "topic_khac_sai_moi_phuong_phap_moi_seed.csv"
    if not wrong_sentiment_path.exists() or not wrong_topic_path.exists():
        logger.error(
            "Thiếu %s hoặc %s - hãy chạy scripts/make_tables.py trước (sinh error_analysis/).",
            wrong_sentiment_path, wrong_topic_path,
        )
        sys.exit(1)

    wrong_sentiment = pd.read_csv(wrong_sentiment_path)
    wrong_topic = pd.read_csv(wrong_topic_path)
    logger.info("Câu Trung lập bị mọi phương pháp/seed đoán sai: %d", len(wrong_sentiment))
    logger.info("Câu Khác bị mọi phương pháp/seed đoán sai: %d", len(wrong_topic))

    rng = np.random.default_rng(RNG_SEED)
    control_sentiment = build_control_group(root, runs_dir, "sentiment", "Trung lập", SENTIMENT_LABELS, N_CONTROL, rng)
    control_topic = build_control_group(root, runs_dir, "topic", "Khác", TOPIC_LABELS, N_CONTROL, rng)
    logger.info("Câu Trung lập đối chứng (CE đúng cả 3 seed, chọn ngẫu nhiên seed=%d): %d", RNG_SEED, len(control_sentiment))
    logger.info("Câu Khác đối chứng (CE đúng cả 3 seed, chọn ngẫu nhiên seed=%d): %d", RNG_SEED, len(control_topic))

    # Nhãn gốc (sentiment + topic) cho MỌI câu - đọc từ test.parquet (dữ liệu gốc, không qua model).
    test_df = pd.read_parquet(root / "data" / "interim" / "test.parquet").reset_index(drop=True)
    test_df["idx"] = test_df.index

    pred_frames_by_task = {
        "sentiment": load_all_predictions(runs_dir, "sentiment"),
        "topic": load_all_predictions(runs_dir, "topic"),
    }

    records = []
    groups = [
        ("lỗi", "Trung lập", "sentiment", wrong_sentiment, SENTIMENT_LABELS),
        ("đối chứng", "Trung lập", "sentiment", control_sentiment, SENTIMENT_LABELS),
        ("lỗi", "Khác", "topic", wrong_topic, TOPIC_LABELS),
        ("đối chứng", "Khác", "topic", control_topic, TOPIC_LABELS),
    ]
    for nhom, lop, task, df_src, label_names in groups:
        frames = pred_frames_by_task[task]
        for _, row in df_src.iterrows():
            idx = int(row["idx"])
            trow = test_df.loc[test_df["idx"] == idx]
            if trow.empty:
                continue
            trow = trow.iloc[0]
            maj = majority_predicted_label(frames, idx, label_names)
            records.append({
                "idx": idx,
                "sentence": trow["sentence"] if "sentence" in trow else row["sentence"],
                "nhom": nhom,
                "lop": lop,
                "nhan_sentiment_goc": SENTIMENT_LABELS[int(trow["sentiment_label"])],
                "nhan_topic_goc": TOPIC_LABELS[int(trow["topic_label"])],
                "nhan_mo_hinh_du_doan_nhieu_nhat": maj,
            })
        logger.info("[%s / %s] đã xử lý %d câu.", nhom, lop, len(df_src))

    key_df = pd.DataFrame(records)
    # Xáo trộn thứ tự (1 lần, seed cố định) - dùng CHUNG thứ tự cho phiếu A/B và key để STT khớp nhau.
    key_df = key_df.sample(frac=1.0, random_state=RNG_SEED).reset_index(drop=True)
    key_df.insert(0, "STT", range(1, len(key_df) + 1))
    key_df["loai_loi"] = ""  # để trống, thầy điền sau

    logger.info("Tổng %d câu (122 kỳ vọng = 45 Trung lập lỗi + 37 Khác lỗi + 20 Trung lập đối chứng + 20 Khác đối chứng).", len(key_df))

    # ------------------------------------------------------------------ #
    # relabel_key.xlsx (chỉ thầy xem)
    key_out = key_df.rename(columns={
        "nhom": "nhóm", "lop": "lớp", "nhan_sentiment_goc": "nhãn cảm xúc gốc",
        "nhan_topic_goc": "nhãn chủ đề gốc", "nhan_mo_hinh_du_doan_nhieu_nhat": "nhãn mô hình dự đoán nhiều nhất",
        "loai_loi": "loại lỗi",
    })[["STT", "idx", "sentence", "nhóm", "lớp", "nhãn cảm xúc gốc", "nhãn chủ đề gốc",
        "nhãn mô hình dự đoán nhiều nhất", "loại lỗi"]]
    key_out = key_out.rename(columns={"sentence": "câu"})
    wb_key = Workbook()
    ws = wb_key.active
    ws.title = "Key"
    ws.append(list(key_out.columns))
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in key_out.itertuples(index=False):
        ws.append(list(row))
    for i, col in enumerate(key_out.columns, start=1):
        ws.column_dimensions[get_column_letter(i)].width = max(12, min(60, int(key_out[col].astype(str).map(len).max() if len(key_out) else 10) + 2))
    key_path = out_dir / "relabel_key.xlsx"
    wb_key.save(key_path)
    logger.info("Đã lưu %s", key_path)

    # ------------------------------------------------------------------ #
    # relabel_annotator_A.xlsx / _B.xlsx (phiếu MÙ - giống nhau)
    blind_cols = ["STT", "câu", "cảm xúc", "chủ đề", "ghi chú"]

    def build_blind_workbook() -> Workbook:
        wb = Workbook()
        ws = wb.active
        ws.title = "Gán nhãn"
        ws.append(blind_cols)
        for c in ws[1]:
            c.font = Font(bold=True)
        for stt, sentence in zip(key_df["STT"], key_df["sentence"]):
            ws.append([stt, sentence, "", "", ""])
        ws.column_dimensions["A"].width = 6
        ws.column_dimensions["B"].width = 70
        ws.column_dimensions["C"].width = 16
        ws.column_dimensions["D"].width = 32
        ws.column_dimensions["E"].width = 30

        dv_sent = DataValidation(type="list", formula1='"' + ",".join(SENTIMENT_LABELS) + '"', allow_blank=True)
        dv_topic = DataValidation(type="list", formula1='"' + ",".join(TOPIC_LABELS) + '"', allow_blank=True)
        ws.add_data_validation(dv_sent)
        ws.add_data_validation(dv_topic)
        last_row = len(key_df) + 1
        dv_sent.add(f"C2:C{last_row}")
        dv_topic.add(f"D2:D{last_row}")

        ws2 = wb.create_sheet("Hướng dẫn")
        ws2.append(["Nhãn", "Định nghĩa ngắn gọn"])
        for c in ws2[1]:
            c.font = Font(bold=True)
        for name, definition in LABEL_DEFS:
            ws2.append([name, definition])
        ws2.column_dimensions["A"].width = 38
        ws2.column_dimensions["B"].width = 90
        return wb

    for name in ("relabel_annotator_A.xlsx", "relabel_annotator_B.xlsx"):
        wb = build_blind_workbook()
        p = out_dir / name
        wb.save(p)
        logger.info("Đã lưu %s", p)

    logger.info("Hoàn tất. Thư mục: %s", out_dir)


if __name__ == "__main__":
    main()
