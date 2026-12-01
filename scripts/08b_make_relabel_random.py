"""R2.7 (REVISION_PLAN, PROTOCOL_REVISION mục 8): phiếu gán nhãn ĐỢT 2 — mẫu ngẫu nhiên phân tầng.

- Khung mẫu: 3.166 câu test trừ các idx đã gán ở đợt 1 (paper_assets/relabel/relabel_key.xlsx).
- 12 tầng sentiment × topic (nhãn gốc), mục tiêu 15 câu/tầng (180). Tầng thiếu -> lấy hết;
  phần thiếu chia đều cho các tầng còn lại (⌊thiếu/số tầng⌋ mỗi tầng, phần lẻ cho các tầng
  chọn ngẫu nhiên), lặp lại tới khi đủ 180.
- + 10 câu lặp lại rút ngẫu nhiên từ các câu (idx khác nhau) của đợt 1.
- 190 dòng, trộn ngẫu nhiên. MỘT bộ sinh numpy.random.default_rng(2027) dùng tuần tự cho:
  (1) phần lẻ khi chia lại, (2) rút trong từng tầng (theo thứ tự tầng cố định), (3) 10 câu lặp,
  (4) hoán vị thứ tự 190 dòng.
- Định dạng phiếu mù + sheet "Hướng dẫn" lấy ĐÚNG từ scripts/08_make_relabel_sheets.py
  (import LABEL_DEFS, SENTIMENT_LABELS, TOPIC_LABELS). Phiếu mù KHÔNG chứa nhãn gốc/tầng/nhóm/dự đoán.

Đầu ra (không ghi đè file đợt 1):
    paper_assets/relabel/relabel2_annotator_A.xlsx, relabel2_annotator_B.xlsx  (giống hệt nhau)
    paper_assets/relabel/relabel2_key.xlsx  (chỉ giảng viên xem)
Cách chạy:
    python scripts/08b_make_relabel_random.py           # từ chối nếu file đã tồn tại
"""
from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from src.config import project_root

RNG_SEED = 2027
N_PER_STRATUM = 15
N_TOTAL = 180
N_REPEAT = 10
MAIN_MODEL = "phobert-v2"
METHODS = ["ce", "weighted_ce", "focal", "cb", "oversample", "logit_adjust"]
SEEDS = [42, 43, 44]


def _load_08(root: Path):
    spec = importlib.util.spec_from_file_location("relabel08", root / "scripts" / "08_make_relabel_sheets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def allocate(avail: dict, rng) -> dict:
    alloc = {s: min(N_PER_STRATUM, avail[s]) for s in avail}
    while sum(alloc.values()) < N_TOTAL:
        remaining = N_TOTAL - sum(alloc.values())
        open_ = [s for s in avail if alloc[s] < avail[s]]
        if not open_:
            raise RuntimeError("Không đủ câu khả dụng để đạt 180.")
        base, extra = divmod(remaining, len(open_))
        lucky = set(rng.choice(len(open_), size=extra, replace=False).tolist()) if extra else set()
        for i, s in enumerate(open_):
            alloc[s] += min(base + (1 if i in lucky else 0), avail[s] - alloc[s])
    return alloc


def majority_pred(root: Path, task: str, names: list[str]) -> pd.Series:
    votes = []
    for m in METHODS:
        for s in SEEDS:
            p = root / "runs" / f"multitask__{MAIN_MODEL}__{m}__s{s}" / "predictions_test.csv"
            votes.append(pd.read_csv(p, usecols=["idx", f"pred_{task}"]).set_index("idx")[f"pred_{task}"])
    v = pd.concat(votes, axis=1)
    return v.apply(lambda r: names[Counter(r.tolist()).most_common(1)[0][0]], axis=1)


def main():
    root = project_root()
    m08 = _load_08(root)
    SENT, TOPIC, LABEL_DEFS = m08.SENTIMENT_LABELS, m08.TOPIC_LABELS, m08.LABEL_DEFS
    out_dir = root / "paper_assets" / "relabel"
    paths = {k: out_dir / f"relabel2_{k}.xlsx" for k in ("annotator_A", "annotator_B", "key")}
    existing = [p.name for p in paths.values() if p.exists()]
    if existing:
        sys.exit(f"Đã có {existing} - không ghi đè. Xoá tay nếu thật sự muốn tạo lại.")

    test = pd.read_parquet(root / "data" / "interim" / "test.parquet").reset_index(drop=True)
    test["idx"] = test.index
    key1 = pd.DataFrame(load_workbook(out_dir / "relabel_key.xlsx", read_only=True)["Key"].values)
    key1.columns = key1.iloc[0]; key1 = key1.iloc[1:].reset_index(drop=True)
    key1["idx"] = key1["idx"].astype(int); key1["STT"] = key1["STT"].astype(int)
    used = sorted(set(key1["idx"]))
    stt1 = key1.groupby("idx")["STT"].apply(lambda s: "+".join(str(x) for x in sorted(s)))

    test["stratum"] = list(zip(test.sentiment_label, test.topic_label))
    pool = test[~test.idx.isin(used)]
    strata = [(s, t) for s in range(len(SENT)) for t in range(len(TOPIC))]
    N_test = test.groupby("stratum").size().reindex(strata, fill_value=0).to_dict()
    avail = {st: int((pool.stratum == st).sum()) for st in strata}

    rng = np.random.default_rng(RNG_SEED)
    alloc = allocate(avail, rng)
    chosen = []
    for st in strata:
        cand = sorted(pool[pool.stratum == st].idx.tolist())
        chosen += [(int(i), st) for i in rng.choice(cand, size=alloc[st], replace=False)] if alloc[st] else []
    repeats = [int(i) for i in rng.choice(used, size=N_REPEAT, replace=False)]
    rows = [{"idx": i, "nhom": "ngẫu nhiên phân tầng", "stratum": st} for i, st in chosen]
    rows += [{"idx": i, "nhom": "lặp lại đợt 1", "stratum": tuple(test.loc[i, "stratum"])} for i in repeats]
    order = rng.permutation(len(rows))
    df = pd.DataFrame([rows[j] for j in order]).reset_index(drop=True)
    df.insert(0, "STT", range(1, len(df) + 1))

    maj_s = majority_pred(root, "sentiment", SENT); maj_t = majority_pred(root, "topic", TOPIC)
    df["câu"] = df.idx.map(test.set_index("idx")["sentence"])
    df["tầng"] = df.stratum.map(lambda st: f"{SENT[st[0]]} × {TOPIC[st[1]]}")
    df["nhãn cảm xúc gốc"] = df.stratum.map(lambda st: SENT[st[0]])
    df["nhãn chủ đề gốc"] = df.stratum.map(lambda st: TOPIC[st[1]])
    df["N_tầng (test)"] = df.stratum.map(N_test)
    df["n_tầng (mẫu)"] = df.apply(lambda r: alloc[r.stratum] if r.nhom.startswith("ngẫu") else "", axis=1)
    df["trọng số tầng N/n"] = df.apply(lambda r: N_test[r.stratum] / alloc[r.stratum] if r.nhom.startswith("ngẫu") else "", axis=1)
    df["STT đợt 1"] = df.apply(lambda r: stt1.get(r.idx, "") if r.nhom.startswith("lặp") else "", axis=1)
    df["dự đoán cảm xúc nhiều nhất (PhoBERT MT, 18 run)"] = df.idx.map(maj_s)
    df["dự đoán chủ đề nhiều nhất (PhoBERT MT, 18 run)"] = df.idx.map(maj_t)
    df = df.rename(columns={"nhom": "nhóm"})
    key_cols = ["STT", "idx", "câu", "nhóm", "tầng", "nhãn cảm xúc gốc", "nhãn chủ đề gốc", "N_tầng (test)", "n_tầng (mẫu)",
                "trọng số tầng N/n", "STT đợt 1", "dự đoán cảm xúc nhiều nhất (PhoBERT MT, 18 run)", "dự đoán chủ đề nhiều nhất (PhoBERT MT, 18 run)"]

    # --- kiểm tra trước khi ghi
    assert len(df) == N_TOTAL + N_REPEAT and df.idx.nunique() == len(df)
    assert not set(df[df["nhóm"].str.startswith("ngẫu")].idx) & set(used)
    assert set(df[df["nhóm"].str.startswith("lặp")].idx) <= set(used)

    # --- key
    wb = Workbook(); ws = wb.active; ws.title = "Key"
    ws.append(key_cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in df[key_cols].itertuples(index=False):
        ws.append(list(r))
    for i, col in enumerate(key_cols, start=1):
        ws.column_dimensions[get_column_letter(i)].width = max(12, min(60, int(df[col].astype(str).map(len).max()) + 2))
    ws2 = wb.create_sheet("Phân bổ tầng")
    ws2.append(["tầng", "N_tầng (test)", "khả dụng (trừ đợt 1)", "n_tầng (mẫu)", "trọng số N/n"])
    for st in strata:
        ws2.append([f"{SENT[st[0]]} × {TOPIC[st[1]]}", N_test[st], avail[st], alloc[st], N_test[st] / alloc[st] if alloc[st] else ""])
    ws3 = wb.create_sheet("Thông tin")
    for line in [("RNG", f"numpy.random.default_rng({RNG_SEED}), dùng tuần tự: chia phần lẻ -> rút từng tầng -> 10 câu lặp -> trộn"),
                 ("Nguồn", "data/interim/test.parquet; loại idx của paper_assets/relabel/relabel_key.xlsx"),
                 ("Quy trình", "docs/PROTOCOL_REVISION.md mục 8; scripts/08b_make_relabel_random.py")]:
        ws3.append(list(line))
    wb.save(paths["key"])

    # --- phiếu mù: đúng định dạng 08_make_relabel_sheets.py::build_blind_workbook
    def build_blind_workbook() -> Workbook:
        wb = Workbook(); ws = wb.active; ws.title = "Gán nhãn"
        ws.append(["STT", "câu", "cảm xúc", "chủ đề", "ghi chú"])
        for c in ws[1]:
            c.font = Font(bold=True)
        for stt, sentence in zip(df["STT"], df["câu"]):
            ws.append([int(stt), sentence, "", "", ""])
        ws.column_dimensions["A"].width = 6; ws.column_dimensions["B"].width = 70
        ws.column_dimensions["C"].width = 16; ws.column_dimensions["D"].width = 32; ws.column_dimensions["E"].width = 30
        dv_s = DataValidation(type="list", formula1='"' + ",".join(SENT) + '"', allow_blank=True)
        dv_t = DataValidation(type="list", formula1='"' + ",".join(TOPIC) + '"', allow_blank=True)
        ws.add_data_validation(dv_s); ws.add_data_validation(dv_t)
        last = len(df) + 1
        dv_s.add(f"C2:C{last}"); dv_t.add(f"D2:D{last}")
        ws2 = wb.create_sheet("Hướng dẫn"); ws2.append(["Nhãn", "Định nghĩa ngắn gọn"])
        for c in ws2[1]:
            c.font = Font(bold=True)
        for name, definition in LABEL_DEFS:
            ws2.append([name, definition])
        ws2.column_dimensions["A"].width = 38; ws2.column_dimensions["B"].width = 90
        return wb
    for k in ("annotator_A", "annotator_B"):
        build_blind_workbook().save(paths[k])

    # --- kiểm tra rò rỉ trên file đã ghi
    for k in ("annotator_A", "annotator_B"):
        wsb = load_workbook(paths[k])["Gán nhãn"]
        vals = [[c.value for c in row] for row in wsb.iter_rows(min_row=2)]
        assert all(v[2] in (None, "") and v[3] in (None, "") and v[4] in (None, "") for v in vals), "phiếu mù có ô nhãn!"
        assert [v[1] for v in vals] == df["câu"].tolist() and [v[0] for v in vals] == df["STT"].tolist()
        assert [c.value for c in wsb[1]] == ["STT", "câu", "cảm xúc", "chủ đề", "ghi chú"]

    dup_text_old = int(df[df["nhóm"].str.startswith("ngẫu")]["câu"].isin(test[test.idx.isin(used)]["sentence"]).sum())
    dup_text_in = int(df["câu"].duplicated().sum())
    print("Phân bổ tầng (tầng: N_test / khả dụng / mẫu):")
    for st in strata:
        print(f"  {SENT[st[0]]:10s} × {TOPIC[st[1]]:32s}: {N_test[st]:5d} / {avail[st]:5d} / {alloc[st]:3d}")
    print(f"Tổng: {len(df)} dòng ({sum(alloc.values())} ngẫu nhiên + {N_REPEAT} lặp lại). Câu lặp (idx): {sorted(repeats)}")
    print(f"Câu ngẫu nhiên có NỘI DUNG trùng 1 câu đợt 1: {dup_text_old}; trùng nội dung trong phiếu: {dup_text_in}")
    print("Đã ghi:", ", ".join(str(p.relative_to(root)) for p in paths.values()))


if __name__ == "__main__":
    main()
