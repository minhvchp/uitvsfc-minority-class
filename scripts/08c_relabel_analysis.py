"""R2.8 (REVISION_PLAN): phân tích phiếu gán nhãn lại đã điền.

--round 1 (mặc định): key = paper_assets/relabel/relabel_key.xlsx, phiếu đã điền ở
    paper_assets/relabel/filled/ (file có 'A' / 'B' trong tên, KHÔNG có 'relabel2').
    So từng chỉ số với GIÁ TRỊ KỲ VỌNG (REVISION_PLAN R2.8); lệch thì báo MISMATCH, exit 3,
    KHÔNG tự chỉnh.
--round 2: key = relabel2_key.xlsx, phiếu relabel2_annotator_{A,B}*.xlsx trong filled/.
    κ, % đồng thuận thô; tỉ lệ "đồng thuận khác nhãn gốc" có trọng số tầng + CI bootstrap phân
    tầng 10.000 lần (RNG 2028); độ ổn định trên 10 câu lặp (so với đợt 1); độ nhạy: F1 có trọng
    số tầng của mọi run chính với nhãn gốc vs nhãn đồng thuận (chỉ trên mẫu ngẫu nhiên).
    Q5 (PROTOCOL_REVISION Sai khác 2026-11-30 22:33, 2026-12-01 07:33): relabel2_sensitivity.csv gộp theo run toàn RTX 3090
    (s42-44 = __hw3090, s45-46 = run không hậu tố; scripts/hw_select.py), relabel2_sensitivity_mixed.csv = cách cũ (run không hậu tố).
--round 2 --annotators ABC (Sai khác 2026-12-01 07:57; KIỂM TRA ĐỘ VỮNG, phân tích chính vẫn là A + B): thêm phiếu
    relabel2_annotator_C*.xlsx. Trên 180 câu ngẫu nhiên: Fleiss κ (3 người; thêm bản 190 dòng để tham khảo); nhãn đa số
    = nhãn được >= 2/3 người chọn (không có đa số -> không xác nhận); tỉ lệ xác nhận nhãn gốc theo lớp gốc, trọng số tầng
    N/n; Cohen κ C–A, C–B (A–B tham khảo). So với EXPECTED_ABC, lệch thì MISMATCH, exit 3, KHÔNG tự chỉnh.
    Đầu ra: paper_assets/revision/T20d_relabel2_three_annotators.csv/.md và T20e_relabel2_transitions.csv/.md
    (bảng chuyển nhãn gốc -> nhãn đồng thuận A+B và -> nhãn đa số A+B+C, theo lớp; số đếm và trọng số tầng).
    Không ghi lại relabel2_*.csv.
--relabel_source csv (bản phát hành, 2026-12-01): đọc relabel/round1_labels.csv, relabel/round2_labels.csv (người gán A/B/C,
    chỉ idx + nhãn, không câu văn, không tên) thay cho các file .xlsx; kết quả phải trùng từng ô với chế độ xlsx.
    --export_relabel_csv: sinh hai file CSV đó từ các file .xlsx (chỉ chạy trong project gốc).
    --r1_version v1512 (đợt 1): dùng nhãn của bản A lưu 15:12 UTC (phân tích độ nhạy, Sai khác 2026-11-29 15:01).

Định nghĩa (đợt 1):
  - "có đủ nhãn": cả A và B đều điền ô của nhiệm vụ đó.
  - nhóm Trung lập -> xét nhãn cảm xúc; nhóm Khác -> xét nhãn chủ đề.
  - giữ nhãn gốc: A = B = nhãn gốc; đồng thuận khác nhãn: A = B ≠ nhãn gốc; bất đồng: A ≠ B.
    Dòng thiếu nhãn bị loại khỏi phân loại.
  - κ trên câu khác nhau: gộp theo idx, giữ lần xuất hiện có STT nhỏ nhất.
  - 6 câu lặp: "giống hệt" = mỗi người gán cho cùng nhãn (cảm xúc và chủ đề) ở cả 2 lần.
Đầu ra: paper_assets/revision/relabel{1,2}_*.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score

from src.config import project_root
from src.evaluation.aggregate import discover_runs

_sp = importlib.util.spec_from_file_location("hw_select", Path(__file__).resolve().parent / "hw_select.py")
HWS = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(HWS)

SENT = ["Tiêu cực", "Trung lập", "Tích cực"]
TOPIC = ["Giảng viên", "Chương trình đào tạo - môn học", "Cơ sở vật chất", "Khác"]

EXPECTED_R1 = {
    "kappa_sentiment_rows": (0.6228, 4), "kappa_topic_rows": (0.3133, 4), "n_rows_complete_sentiment": (121, 0),
    "n_rows_complete_topic": (121, 0), "raw_agree_sentiment_pct": (76.9, 1), "raw_agree_topic_pct": (52.1, 1),
    "kappa_sentiment_unique": (0.6204, 4), "kappa_topic_unique": (0.3178, 4), "n_unique_complete": (115, 0),
    "neutral_err_keep": (9, 0), "neutral_err_consensus_diff": (22, 0), "neutral_err_disagree": (14, 0),
    "neutral_err_diff_to_positive": (19, 0), "neutral_err_diff_to_negative": (3, 0),
    "neutral_consensus_eq_model": (22, 0), "neutral_consensus_n": (22, 0),
    "other_consensus_eq_model": (9, 0), "other_consensus_n": (9, 0),
    "other_err_n": (36, 0), "other_err_keep": (5, 0), "other_err_consensus_diff": (9, 0), "other_err_disagree": (22, 0),
    "ctrl_neutral_keep": (18, 0), "ctrl_neutral_n": (20, 0), "ctrl_other_keep": (15, 0), "ctrl_other_n": (20, 0),
    "dup_both_annotators_identical": (6, 0), "dup_n": (6, 0),
}


# Giá trị đối chiếu cho --annotators ABC (người dùng cung cấp 2026-12-01): (giá trị, số chữ số so sánh)
EXPECTED_ABC = {
    ("fleiss_kappa", "sentiment"): (0.646, 3), ("fleiss_kappa", "topic"): (0.646, 3),
    ("confirm_pct", "Trung lập"): (66.6, 1), ("confirm_pct", "Khác"): (43.0, 1), ("confirm_pct", "Tiêu cực"): (68.8, 1),
    ("confirm_pct", "Tích cực"): (93.9, 1), ("confirm_pct", "Giảng viên"): (94.2, 1),
}


def norm(v):
    if v is None or (isinstance(v, float) and v != v):
        return ""
    s = unicodedata.normalize("NFC", str(v)).strip()
    return " ".join(s.split())


def read_sheet(path: Path, sheet: str) -> pd.DataFrame:
    ws = load_workbook(path, read_only=True, data_only=True)[sheet]
    rows = list(ws.values)
    df = pd.DataFrame(rows[1:], columns=[norm(c) for c in rows[0]])
    return df[df["STT"].notna()].assign(STT=lambda d: d["STT"].astype(int))


def find_filled(filled_dir: Path, prefix: str, whos: str = "AB") -> dict[str, Path]:
    out = {}
    for p in sorted(filled_dir.glob("*.xlsx")):
        n = p.name
        if prefix == "relabel2" and not n.startswith("relabel2"):
            continue
        if prefix == "relabel" and n.startswith("relabel2"):
            continue
        stem = p.stem.replace("annotator", "")
        for who in whos:
            if f"_{who}" in stem or stem.endswith(who) or f"{who}_" in stem:
                out.setdefault(who, p)
    if set(out) != set(whos):
        sys.exit(f"Không tìm thấy đủ {len(whos)} phiếu đã điền ({', '.join(f'{prefix}*{w}*.xlsx' for w in whos)}) trong {filled_dir}. Tìm thấy: {out}")
    return out


# ------------------------------------------------------------------ nguồn nhãn: xlsx (gốc) hoặc csv (phát hành)
SRC = {"mode": "xlsx", "relabel_dir": None, "r1_version": "official"}  # đặt trong main() / bởi script 14
EN = {"Tiêu cực": "Negative", "Trung lập": "Neutral", "Tích cực": "Positive", "Giảng viên": "Lecturer",
      "Chương trình đào tạo - môn học": "Training program", "Cơ sở vật chất": "Facility", "Khác": "Other",
      "lỗi": "model_error", "đối chứng": "control", "ngẫu nhiên phân tầng": "stratified_random", "lặp lại đợt 1": "repeat_of_round1", "": ""}
VI = {v: k for k, v in EN.items()}
R1_COLS = {"STT": "row", "idx": "idx", "nhóm": "group", "lớp": "class", "nhãn cảm xúc gốc": "orig_sentiment", "nhãn chủ đề gốc": "orig_topic",
           "nhãn mô hình dự đoán nhiều nhất": "model_majority_pred"}
R2_COLS = {"STT": "row", "idx": "idx", "nhóm": "group", "tầng": "stratum", "nhãn cảm xúc gốc": "orig_sentiment", "nhãn chủ đề gốc": "orig_topic",
           "N_tầng (test)": "stratum_N_test", "n_tầng (mẫu)": "stratum_n_sample", "trọng số tầng N/n": "stratum_weight_N_over_n",
           "STT đợt 1": "round1_row", "dự đoán cảm xúc nhiều nhất (PhoBERT MT, 18 run)": "model_majority_pred_sentiment",
           "dự đoán chủ đề nhiều nhất (PhoBERT MT, 18 run)": "model_majority_pred_topic"}
LABEL_COLS = {"nhóm", "lớp", "nhãn cảm xúc gốc", "nhãn chủ đề gốc", "nhãn mô hình dự đoán nhiều nhất",
              "dự đoán cảm xúc nhiều nhất (PhoBERT MT, 18 run)", "dự đoán chủ đề nhiều nhất (PhoBERT MT, 18 run)"}


def _en(v):
    v = norm(v)
    if " × " in v:
        return " x ".join(EN[x] for x in v.split(" × "))
    return EN[v]


def _vi(v):
    v = "" if v != v else str(v)
    if " x " in v:
        return " × ".join(VI[x] for x in v.split(" x "))
    return VI[v]


def _merge_C(m: pd.DataFrame, C: pd.DataFrame) -> pd.DataFrame:
    C = C.rename(columns=lambda c: c if c == "STT" else c.lower())
    c = C[["STT", "câu", "cảm xúc", "chủ đề", "ghi chú"]].rename(columns={"câu": "câu_C", "cảm xúc": "sent_C", "chủ đề": "topic_C", "ghi chú": "note_C"})
    m = m.merge(c, on="STT", how="left")
    for col in ("sent_C", "topic_C", "câu_C", "note_C"):
        m[col] = m[col].map(norm)
    bad_text = m[m["câu_C"] != m["câu"].map(norm)]
    if len(bad_text):
        sys.exit(f"Câu trong phiếu C KHÔNG khớp key ở STT {bad_text.STT.tolist()[:10]}")
    for col, labels in (("sent_C", SENT), ("topic_C", TOPIC)):
        odd = sorted(set(m[col]) - set(labels) - {""})
        if odd:
            sys.exit(f"Nhãn lạ trong cột {col}: {odd}")
    return m


def _sup_A(root: Path) -> Path:
    """Bản A lưu 15:12 UTC (bản giảng viên giữ) trong paper_assets/relabel/."""
    c = sorted((root / "paper_assets" / "relabel").glob("supervisor_copy_A*.xlsx"))
    if len(c) != 1:
        sys.exit(f"Cần đúng 1 file supervisor_copy_A*.xlsx trong paper_assets/relabel, tìm thấy {[x.name for x in c]}")
    return c[0]


def load_xlsx(root: Path, filled_dir: Path, rnd: int, whos: str = "AB", r1_version: str = "official") -> pd.DataFrame:
    key = read_sheet(root / "paper_assets" / "relabel" / ("relabel_key.xlsx" if rnd == 1 else "relabel2_key.xlsx"), "Key")
    key["idx"] = key["idx"].astype(int)
    f = find_filled(filled_dir, "relabel" if rnd == 1 else "relabel2", whos)
    A = _sup_A(root) if (rnd == 1 and r1_version == "v1512") else f["A"]
    print(f"Phiếu đợt {rnd}: " + ", ".join(f"{w}={(A if w == 'A' else f[w]).name}" for w in whos))
    m = merge(key, read_sheet(A, "Gán nhãn"), read_sheet(f["B"], "Gán nhãn"))
    if "C" in whos:
        m = _merge_C(m, read_sheet(f["C"], "Gán nhãn"))
    return m


def load_csv(root: Path, rnd: int, whos: str = "AB", r1_version: str = "official") -> pd.DataFrame:
    """Đọc relabel/round{1,2}_labels.csv, trả DataFrame cùng cột (tên tiếng Việt) như load_xlsx (không có cột câu)."""
    d = Path(SRC["relabel_dir"] or (root / "relabel"))
    cols = R1_COLS if rnd == 1 else R2_COLS
    df = pd.read_csv(d / f"round{rnd}_labels.csv", encoding="utf-8-sig", dtype={"round1_row": str}, keep_default_na=False, na_values=[""])
    m = pd.DataFrame({vi: df[en] for vi, en in cols.items()})
    for c in LABEL_COLS & set(m.columns):
        m[c] = m[c].map(_vi)
    if "tầng" in m.columns:
        m["tầng"] = m["tầng"].map(_vi)
    for w in whos:
        src = f"{w}_v1512" if (rnd == 1 and w == "A" and r1_version == "v1512") else w
        m[f"sent_{w}"] = df[f"{src}_sentiment"].map(_vi); m[f"topic_{w}"] = df[f"{src}_topic"].map(_vi)
        m[f"note_{w}"] = np.where(df[f"{src}_has_note"].astype(bool), "(có ghi chú)", "")
    for c, labels in [(f"{t}_{w}", SENT if t == "sent" else TOPIC) for w in whos for t in ("sent", "topic")]:
        odd = sorted(set(m[c]) - set(labels) - {""})
        if odd:
            sys.exit(f"Nhãn lạ trong cột {c}: {odd}")
    print(f"Nhãn đợt {rnd} từ {d / f'round{rnd}_labels.csv'} (người gán {whos}{', A = bản 15:12' if rnd == 1 and r1_version == 'v1512' else ''})")
    return m


def load_round(root: Path, filled_dir: Path, rnd: int, whos: str = "AB", r1_version: str | None = None) -> pd.DataFrame:
    r1v = r1_version or SRC["r1_version"]
    return load_csv(root, rnd, whos, r1v) if SRC["mode"] == "csv" else load_xlsx(root, filled_dir, rnd, whos, r1v)


def export_relabel_csv(root: Path, filled_dir: Path, out: Path) -> None:
    """Sinh relabel/round1_labels.csv, round2_labels.csv từ .xlsx: tên tiếng Anh, chỉ idx + nhãn, KHÔNG câu văn, KHÔNG ghi chú/tên."""
    out.mkdir(parents=True, exist_ok=True)
    for rnd, whos, cols in ((1, "AB", R1_COLS), (2, "ABC", R2_COLS)):
        m = load_xlsx(root, filled_dir, rnd, whos)
        df = pd.DataFrame({"split": "test", **{en: m[vi] for vi, en in cols.items()}})
        for vi in LABEL_COLS & set(cols):
            df[cols[vi]] = df[cols[vi]].map(_en)
        if "tầng" in cols:
            df["stratum"] = df["stratum"].map(_en)
        for w in whos:
            df[f"{w}_sentiment"] = m[f"sent_{w}"].map(_en); df[f"{w}_topic"] = m[f"topic_{w}"].map(_en); df[f"{w}_has_note"] = m[f"note_{w}"] != ""
        if rnd == 1:  # bản A 15:12 UTC (độ nhạy, T20c)
            v = load_xlsx(root, filled_dir, 1, "AB", "v1512").set_index("STT").loc[m.STT]
            df["A_v1512_sentiment"] = v["sent_A"].map(_en).to_numpy(); df["A_v1512_topic"] = v["topic_A"].map(_en).to_numpy()
            df["A_v1512_has_note"] = (v["note_A"] != "").to_numpy()
        bad = [c for c in df.columns if df[c].astype(str).str.len().max() > 60]
        assert not bad, f"cột có chuỗi dài (nghi câu văn): {bad}"
        p = out / f"round{rnd}_labels.csv"
        df.to_csv(p, index=False, encoding="utf-8-sig")
        print(f"-> {p} ({len(df)} dòng, {len(df.columns)} cột)")


def merge(key: pd.DataFrame, A: pd.DataFrame, B: pd.DataFrame) -> pd.DataFrame:
    # Phiếu có thể là mẫu cũ ("câu", "cảm xúc"...) hoặc mẫu mới viết hoa + thêm cột phụ ("Câu", "Cảm xúc"...): so tiêu đề không phân biệt hoa/thường.
    A = A.rename(columns=lambda c: c if c == "STT" else c.lower()); B = B.rename(columns=lambda c: c if c == "STT" else c.lower())
    a = A[["STT", "câu", "cảm xúc", "chủ đề", "ghi chú"]].rename(columns={"câu": "câu_A", "cảm xúc": "sent_A", "chủ đề": "topic_A", "ghi chú": "note_A"})
    b = B[["STT", "câu", "cảm xúc", "chủ đề", "ghi chú"]].rename(columns={"câu": "câu_B", "cảm xúc": "sent_B", "chủ đề": "topic_B", "ghi chú": "note_B"})
    m = key.merge(a, on="STT", how="left").merge(b, on="STT", how="left")
    for c in ("sent_A", "sent_B", "topic_A", "topic_B", "note_A", "note_B", "câu_A", "câu_B"):
        m[c] = m[c].map(norm)
    bad_text = m[(m["câu_A"] != m["câu"].map(norm)) | (m["câu_B"] != m["câu"].map(norm))]
    if len(bad_text):
        sys.exit(f"Câu trong phiếu đã điền KHÔNG khớp key ở STT {bad_text.STT.tolist()[:10]} - phiếu bị đổi thứ tự/sửa câu?")
    for c, labels in (("sent_A", SENT), ("sent_B", SENT), ("topic_A", TOPIC), ("topic_B", TOPIC)):
        odd = sorted(set(m[c]) - set(labels) - {""})
        if odd:
            sys.exit(f"Nhãn lạ trong cột {c}: {odd}")
    return m


def kappa_block(df, task):
    a, b = (f"sent_A", "sent_B") if task == "sentiment" else ("topic_A", "topic_B")
    d = df[(df[a] != "") & (df[b] != "")]
    return cohen_kappa_score(d[a], d[b]), len(d), 100.0 * (d[a] == d[b]).mean()


def classify(df, task, orig_col):
    a, b = ("sent_A", "sent_B") if task == "sentiment" else ("topic_A", "topic_B")
    d = df[(df[a] != "") & (df[b] != "")].copy()
    d["cat"] = np.where(d[a] != d[b], "bất đồng", np.where(d[a] == d[orig_col], "giữ nhãn gốc", "đồng thuận khác nhãn gốc"))
    d["consensus"] = np.where(d[a] == d[b], d[a], "")
    return d


def round1(root, filled_dir, out_dir):
    m = load_round(root, filled_dir, 1)
    r = {}
    r["kappa_sentiment_rows"], r["n_rows_complete_sentiment"], r["raw_agree_sentiment_pct"] = kappa_block(m, "sentiment")
    r["kappa_topic_rows"], r["n_rows_complete_topic"], r["raw_agree_topic_pct"] = kappa_block(m, "topic")
    uniq = m.sort_values("STT").drop_duplicates("idx")
    uc = uniq[(uniq.sent_A != "") & (uniq.sent_B != "") & (uniq.topic_A != "") & (uniq.topic_B != "")]
    r["kappa_sentiment_unique"] = cohen_kappa_score(uc.sent_A, uc.sent_B); r["kappa_topic_unique"] = cohen_kappa_score(uc.topic_A, uc.topic_B)
    r["n_unique_complete"] = len(uc)
    ne = classify(m[(m["nhóm"] == "lỗi") & (m["lớp"] == "Trung lập")], "sentiment", "nhãn cảm xúc gốc")
    oe = classify(m[(m["nhóm"] == "lỗi") & (m["lớp"] == "Khác")], "topic", "nhãn chủ đề gốc")
    for name, d in (("neutral_err", ne), ("other_err", oe)):
        vc = d.cat.value_counts()
        r[f"{name}_keep"] = int(vc.get("giữ nhãn gốc", 0)); r[f"{name}_consensus_diff"] = int(vc.get("đồng thuận khác nhãn gốc", 0))
        r[f"{name}_disagree"] = int(vc.get("bất đồng", 0))
    r["other_err_n"] = len(oe)
    nd = ne[ne.cat == "đồng thuận khác nhãn gốc"]
    r["neutral_err_diff_to_positive"] = int((nd.consensus == "Tích cực").sum()); r["neutral_err_diff_to_negative"] = int((nd.consensus == "Tiêu cực").sum())
    od = oe[oe.cat == "đồng thuận khác nhãn gốc"]
    mp = "nhãn mô hình dự đoán nhiều nhất"
    r["neutral_consensus_eq_model"] = int((nd.consensus == nd[mp].map(norm)).sum()); r["neutral_consensus_n"] = len(nd)
    r["other_consensus_eq_model"] = int((od.consensus == od[mp].map(norm)).sum()); r["other_consensus_n"] = len(od)
    for name, cls, task, oc in (("ctrl_neutral", "Trung lập", "sentiment", "nhãn cảm xúc gốc"), ("ctrl_other", "Khác", "topic", "nhãn chủ đề gốc")):
        d = classify(m[(m["nhóm"] == "đối chứng") & (m["lớp"] == cls)], task, oc)
        r[f"{name}_keep"] = int((d.cat == "giữ nhãn gốc").sum()); r[f"{name}_n"] = len(d)
        r[f"{name}_consensus_diff"] = int((d.cat == "đồng thuận khác nhãn gốc").sum())
    dup = m[m.idx.duplicated(keep=False)].sort_values(["idx", "STT"])
    same_self = same_all = 0
    for _, g in dup.groupby("idx"):
        x, y = g.iloc[0], g.iloc[1]
        s = all(x[c] == y[c] and x[c] != "" for c in ("sent_A", "topic_A", "sent_B", "topic_B"))
        same_self += s
        same_all += s and x.sent_A == x.sent_B and x.topic_A == x.topic_B
    r["dup_both_annotators_identical"] = same_self; r["dup_n"] = dup.idx.nunique(); r["dup_identical_and_A_eq_B"] = same_all
    missing = m[(m.sent_A == "") | (m.sent_B == "") | (m.topic_A == "") | (m.topic_B == "")][["STT", "idx", "nhóm", "lớp", "sent_A", "topic_A", "sent_B", "topic_B"]]
    r["rows_with_missing_label"] = ";".join(f"STT{int(s)}" for s in missing.STT)
    r["n_needs_context_note_A"] = int((m.note_A != "").sum()); r["n_needs_context_note_B"] = int((m.note_B != "").sum())

    rows, bad = [], 0
    for k, v in r.items():
        exp = EXPECTED_R1.get(k)
        if exp is None:
            rows.append({"metric": k, "value": v, "expected": "", "status": "(thông tin)"}); continue
        e, d = exp
        ok = round(float(v), d) == round(float(e), d)
        bad += not ok
        rows.append({"metric": k, "value": round(float(v), 6), "expected": e, "status": "OK" if ok else "MISMATCH"})
    res = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "relabel1_analysis.csv", index=False, encoding="utf-8-sig")
    items = pd.concat([ne.assign(group="Neutral sai"), oe.assign(group="Other sai")])
    items.to_csv(out_dir / "relabel1_items.csv", index=False, encoding="utf-8-sig")
    print(res.to_string(index=False))
    print(f"\n{'TẤT CẢ KHỚP GIÁ TRỊ KỲ VỌNG' if bad == 0 else f'{bad} CHỈ SỐ LỆCH GIÁ TRỊ KỲ VỌNG - KHÔNG tự chỉnh, báo lại'} -> {out_dir / 'relabel1_analysis.csv'}")
    return bad


def weighted_f1(y_true, y_pred, w, k):
    cm = np.zeros((k, k))
    np.add.at(cm, (y_true, y_pred), w)
    tp = np.diag(cm); pp = cm.sum(0); tt = cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(pp + tt > 0, 2 * tp / (pp + tt), 0.0)
    return f


def round2(root, filled_dir, out_dir, n_boot=10000):
    m = load_round(root, filled_dir, 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    rnd = m[m["nhóm"].str.startswith("ngẫu")].copy()
    rnd["w"] = rnd["trọng số tầng N/n"].astype(float)
    res = []
    for scope, d in (("ngẫu nhiên (180)", rnd), ("toàn phiếu (190)", m)):
        for task in ("sentiment", "topic"):
            kap, n, raw = kappa_block(d, task)
            res.append({"scope": scope, "metric": f"kappa_{task}", "value": kap, "n": n})
            res.append({"scope": scope, "metric": f"raw_agree_{task}_pct", "value": raw, "n": n})
    rng = np.random.default_rng(2028)
    strata = rnd["tầng"].unique().tolist()
    for task, oc in (("sentiment", "nhãn cảm xúc gốc"), ("topic", "nhãn chủ đề gốc")):
        a, b = ("sent_A", "sent_B") if task == "sentiment" else ("topic_A", "topic_B")
        d = rnd[(rnd[a] != "") & (rnd[b] != "")].copy()
        d["diff"] = ((d[a] == d[b]) & (d[a] != d[oc])).astype(float)
        d["keep"] = ((d[a] == d[b]) & (d[a] == d[oc])).astype(float)
        d["dis"] = (d[a] != d[b]).astype(float)
        N = d.groupby("tầng")["N_tầng (test)"].first().astype(float)
        for col, label in (("diff", "đồng thuận khác nhãn gốc"), ("keep", "giữ nhãn gốc"), ("dis", "bất đồng")):
            est = float((d.groupby("tầng")[col].mean() * N).sum() / N.sum())
            groups = [d[d["tầng"] == s][col].to_numpy() for s in N.index]
            boots = np.empty(n_boot)
            for i in range(n_boot):
                boots[i] = sum(g[rng.integers(0, len(g), len(g))].mean() * N[s] for g, s in zip(groups, N.index)) / N.sum()
            lo, hi = np.percentile(boots, [2.5, 97.5])
            res.append({"scope": "ước lượng có trọng số tầng cho test", "metric": f"{task}: {label} (%)", "value": 100 * est,
                        "n": len(d), "ci95_lo": 100 * lo, "ci95_hi": 100 * hi})
    # ổn định theo thời gian (10 câu lặp) so với đợt 1
    rep = m[m["nhóm"].str.startswith("lặp")]
    if len(rep):
        try:
            m1 = load_round(root, filled_dir, 1, r1_version="official").sort_values("STT").drop_duplicates("idx").set_index("idx")
            for who in ("A", "B"):
                for task, c in (("sentiment", f"sent_{who}"), ("topic", f"topic_{who}")):
                    pairs = [(r[c], m1.loc[r.idx, c]) for _, r in rep.iterrows() if r[c] != "" and m1.loc[r.idx, c] != ""]
                    res.append({"scope": "10 câu lặp (đợt 2 vs đợt 1)", "metric": f"{who} {task} giống đợt 1",
                                "value": sum(x == y for x, y in pairs), "n": len(pairs)})
        except SystemExit as e:
            print(f"(bỏ qua độ ổn định: {e})")
    pd.DataFrame(res).to_csv(out_dir / "relabel2_analysis.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(res).to_string(index=False))

    # độ nhạy: F1 có trọng số tầng, nhãn gốc vs nhãn đồng thuận (bất đồng -> giữ nhãn gốc)
    sens = []
    s_orig = rnd["nhãn cảm xúc gốc"].map(SENT.index).to_numpy(); t_orig = rnd["nhãn chủ đề gốc"].map(TOPIC.index).to_numpy()
    s_new = np.where((rnd.sent_A == rnd.sent_B) & (rnd.sent_A != ""), rnd.sent_A, rnd["nhãn cảm xúc gốc"]); s_new = np.array([SENT.index(x) for x in s_new])
    t_new = np.where((rnd.topic_A == rnd.topic_B) & (rnd.topic_A != ""), rnd.topic_A, rnd["nhãn chủ đề gốc"]); t_new = np.array([TOPIC.index(x) for x in t_new])
    w = rnd.w.to_numpy(); ids = rnd.idx.to_numpy()
    for d in sorted((root / "runs").iterdir()):
        parts = d.name.split("__")
        if len(parts) < 4 or d.name.startswith("_") or parts[1].startswith("tfidf") or parts[1] == "visobert":
            continue
        if not (d / "STATUS").exists() or (d / "STATUS").read_text(encoding="utf-8").strip() != "finished":
            continue
        p = pd.read_csv(d / "predictions_test.csv", encoding="utf-8-sig").set_index("idx")
        for task, yo, yn, k, minority in (("sentiment", s_orig, s_new, 3, 1), ("topic", t_orig, t_new, 4, 3)):
            if f"pred_{task}" not in p.columns:
                continue
            yp = p.loc[ids, f"pred_{task}"].to_numpy()
            fo, fn = weighted_f1(yo, yp, w, k), weighted_f1(yn, yp, w, k)
            sens.append({"run_name": d.name, "arch": parts[0], "model": parts[1], "method": parts[2], "seed": parts[3],
                         "suffix": "__".join(parts[4:]), "task": task, "macro_f1_orig": 100 * fo.mean(), "macro_f1_consensus": 100 * fn.mean(),
                         "minority_f1_orig": 100 * fo[minority], "minority_f1_consensus": 100 * fn[minority]})
    sd = pd.DataFrame(sens)
    sd["delta_macro_f1"] = sd.macro_f1_consensus - sd.macro_f1_orig; sd["delta_minority_f1"] = sd.minority_f1_consensus - sd.minority_f1_orig
    sd.to_csv(out_dir / "relabel2_sensitivity_per_run.csv", index=False, encoding="utf-8-sig")
    allr = discover_runs(root / "runs", include_suffixed=True)
    for hw, fname in (("3090", "relabel2_sensitivity.csv"), ("mixed", "relabel2_sensitivity_mixed.csv")):
        agg = aggregate_sensitivity(sd, {r.run_name for r in HWS.select_main(allr, hw)[0]}, hw)
        agg.to_csv(out_dir / fname, index=False, encoding="utf-8-sig")
        print(f"-> {out_dir}/{fname} ({len(agg)} cấu hình, run: {hw})")
    return 0


def aggregate_sensitivity(sd: pd.DataFrame, names: set, hardware: str) -> pd.DataFrame:
    """Gộp độ nhạy theo cấu hình trên tập run chính `names` (hw_select.select_main), mean qua seed."""
    agg = sd[sd.run_name.isin(names)].groupby(["model", "arch", "method", "task"]).agg(
        n_seeds=("seed", "size"), seeds=("seed", lambda x: ",".join(sorted(x))), macro_f1_orig=("macro_f1_orig", "mean"),
        macro_f1_consensus=("macro_f1_consensus", "mean"), delta_macro_f1=("delta_macro_f1", "mean"), minority_f1_orig=("minority_f1_orig", "mean"),
        minority_f1_consensus=("minority_f1_consensus", "mean"), delta_minority_f1=("delta_minority_f1", "mean")).reset_index()
    agg.insert(4, "hardware", "RTX 3090 (s42-44 __hw3090, s45-46 run chính)" if hardware == "3090" else "lẫn máy (s42-44 RTX 4060, s45-46 RTX 3090)")
    return agg


def fleiss_kappa(labels: np.ndarray, cats: list[str]) -> float:
    """labels: mảng (n_câu, n_người) nhãn chuỗi, không ô trống."""
    n, r = labels.shape
    cnt = np.stack([(labels == c).sum(1) for c in cats], axis=1).astype(float)
    p_i = ((cnt * (cnt - 1)).sum(1)) / (r * (r - 1))
    p_j = cnt.sum(0) / (n * r)
    pe = (p_j ** 2).sum()
    return float((p_i.mean() - pe) / (1 - pe))


def majority(row: list[str]) -> str:
    for lab in set(row):
        if row.count(lab) >= 2:
            return lab
    return ""


def round2_abc(root, filled_dir, out_dir):
    m = load_round(root, filled_dir, 2, "ABC")
    rnd = m[m["nhóm"].str.startswith("ngẫu")].copy()
    rnd["w"] = rnd["trọng số tầng N/n"].astype(float)
    rows = []
    for task, cats, oc in (("sentiment", SENT, "nhãn cảm xúc gốc"), ("topic", TOPIC, "nhãn chủ đề gốc")):
        cols = [f"{'sent' if task == 'sentiment' else 'topic'}_{w}" for w in "ABC"]
        for scope, d in (("ngẫu nhiên (180)", rnd), ("toàn phiếu (190)", m)):
            d = d[(d[cols] != "").all(axis=1)]
            rows.append({"part": "A. Fleiss κ (A, B, C)", "scope": scope, "task": task, "metric": "fleiss_kappa", "class": "",
                         "value": fleiss_kappa(d[cols].to_numpy(), cats), "n": len(d)})
        d = rnd[(rnd[cols] != "").all(axis=1)].copy()
        for a, b in (("C", "A"), ("C", "B"), ("A", "B")):
            ca, cb = cols["ABC".index(a)], cols["ABC".index(b)]
            rows.append({"part": "B. Cohen κ từng cặp", "scope": "ngẫu nhiên (180)", "task": task, "metric": f"kappa_{a}-{b}", "class": "",
                         "value": cohen_kappa_score(d[ca], d[cb]), "n": len(d), "raw_agree_pct": 100 * float((d[ca] == d[cb]).mean()),
                         "note": "tham khảo (phân tích chính A + B)" if (a, b) == ("A", "B") else ""})
        d["maj"] = [majority(list(r)) for r in d[cols].itertuples(index=False)]
        d["orig"] = d[oc].map(norm)
        d["confirm"] = (d.maj == d.orig).astype(float); d["nomaj"] = (d.maj == "").astype(float)
        d["diff"] = ((d.maj != "") & (d.maj != d.orig)).astype(float)
        for cls in cats:
            g = d[d.orig == cls]
            if not len(g):
                continue
            rows.append({"part": "C. xác nhận nhãn gốc theo lớp gốc (đa số 2/3, trọng số tầng)", "scope": "ngẫu nhiên (180)", "task": task, "metric": "confirm_pct",
                         "class": cls, "value": 100 * float((g.confirm * g.w).sum() / g.w.sum()), "n": len(g),
                         "confirm_pct_unweighted": 100 * float(g.confirm.mean()), "no_majority_pct_weighted": 100 * float((g.nomaj * g.w).sum() / g.w.sum()),
                         "majority_differs_pct_weighted": 100 * float((g["diff"] * g.w).sum() / g.w.sum())})
        N = d.groupby("tầng")["N_tầng (test)"].first().astype(float)
        for col, lab in (("confirm", "đa số = nhãn gốc"), ("diff", "đa số khác nhãn gốc"), ("nomaj", "không có đa số")):
            est = float((d.groupby("tầng")[col].mean() * N).sum() / N.sum())
            rows.append({"part": "D. toàn test, trọng số tầng (đối chiếu A + B ở relabel2_analysis.csv)", "scope": "ngẫu nhiên (180)", "task": task,
                         "metric": f"{lab} (%)", "class": "", "value": 100 * est, "n": len(d)})
    t20e(rnd, out_dir)
    df = pd.DataFrame(rows)
    df["expected"] = np.nan; df["status"] = "(thông tin)"
    bad = 0
    for i, r in df.iterrows():
        k = (r.metric, r.task) if r.metric == "fleiss_kappa" and r.scope == "ngẫu nhiên (180)" else ((r.metric, r["class"]) if r.metric == "confirm_pct" else None)
        if k in EXPECTED_ABC:
            e, nd = EXPECTED_ABC[k]
            ok = round(float(r.value), nd) == round(e, nd)
            df.loc[i, "expected"] = e; df.loc[i, "status"] = "OK" if ok else "MISMATCH"; bad += not ok
    n_exp = int((df.status != "(thông tin)").sum())
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "T20d_relabel2_three_annotators.csv", index=False, encoding="utf-8-sig")
    md = df.copy()
    for col in md.columns:
        if pd.api.types.is_float_dtype(md[col]):
            md[col] = md[col].map(lambda x: "" if x != x else f"{x:.4f}" if abs(x) < 1.5 else f"{x:.2f}")
    (out_dir / "T20d_relabel2_three_annotators.md").write_text(
        "# T20d. Đợt 2, kiểm tra độ vững với 3 người gán (A, B, C)\n\n" + md.to_markdown(index=False, disable_numparse=True) +
        "\n\n- Sai khác 2026-12-01 07:57: C không có trong protocol gốc; phân tích chính vẫn là A + B (T20, relabel2_analysis.csv). Bảng này chỉ để kiểm tra độ vững.\n"
        "- Nhãn đa số = nhãn được ít nhất 2/3 người chọn; câu không có đa số tính là không xác nhận. Trọng số tầng N/n như relabel2_analysis.csv.\n"
        f"- Đối chiếu giá trị người dùng cung cấp: {n_exp - bad}/{n_exp} khớp (κ so 3 chữ số, % so 1 chữ số). MISMATCH không tự chỉnh.\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df.drop(columns=["part"]).to_string(index=False))
    print(f"\n{'TẤT CẢ KHỚP GIÁ TRỊ ĐỐI CHIẾU' if bad == 0 else f'{bad}/{n_exp} CHỈ SỐ LỆCH GIÁ TRỊ ĐỐI CHIẾU - KHÔNG tự chỉnh, báo lại'} -> {out_dir / 'T20d_relabel2_three_annotators.csv'}")
    return bad


def t20e(rnd: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Bảng chuyển nhãn gốc -> nhãn đồng thuận A+B (A ≠ B: 'bất đồng') và -> nhãn đa số A+B+C ('không có đa số'),
    theo lớp gốc, trên 180 câu ngẫu nhiên; số đếm và có trọng số tầng (w = N/n: số câu test ước lượng)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for task, cats, oc, p in (("sentiment", SENT, "nhãn cảm xúc gốc", "sent"), ("topic", TOPIC, "nhãn chủ đề gốc", "topic")):
        cols = [f"{p}_{w}" for w in "ABC"]
        d = rnd[(rnd[cols] != "").all(axis=1)].copy()
        d["orig"] = d[oc].map(norm)
        d["AB"] = np.where(d[cols[0]] == d[cols[1]], d[cols[0]], "bất đồng (A ≠ B)")
        d["ABC"] = [majority(list(r)) or "không có đa số" for r in d[cols].itertuples(index=False)]
        for scheme, col, extra in (("A+B đồng thuận", "AB", "bất đồng (A ≠ B)"), ("A+B+C đa số 2/3", "ABC", "không có đa số")):
            for o in cats:
                g = d[d.orig == o]
                if not len(g):
                    continue
                for tgt in cats + [extra]:
                    h = g[g[col] == tgt]
                    rows.append({"scheme": scheme, "task": task, "orig_label": o, "target": tgt, "is_orig": tgt == o,
                                 "n": len(h), "n_row": len(g), "pct_row": 100 * len(h) / len(g),
                                 "n_weighted": float(h.w.sum()), "n_weighted_row": float(g.w.sum()), "pct_row_weighted": 100 * float(h.w.sum() / g.w.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "T20e_relabel2_transitions.csv", index=False, encoding="utf-8-sig")
    txt = "# T20e. Đợt 2: chuyển nhãn gốc → nhãn đồng thuận A+B và → nhãn đa số A+B+C (180 câu ngẫu nhiên phân tầng)\n\n"
    for (scheme, task), g in df.groupby(["scheme", "task"], sort=False):
        piv = g.pivot(index="orig_label", columns="target", values="n").reindex(index=[c for c in (SENT if task == "sentiment" else TOPIC) if c in set(g.orig_label)],
                                                                             columns=list(dict.fromkeys(g.target)))
        pw = g.pivot(index="orig_label", columns="target", values="pct_row_weighted").reindex(index=piv.index, columns=piv.columns)
        cell = piv.astype(int).astype(str) + " (" + pw.map(lambda x: f"{x:.1f}") + "%)"
        cell.insert(0, "n", g.groupby("orig_label").n_row.first().reindex(piv.index))
        txt += f"## {scheme}, {task}\n\n" + cell.reset_index().rename(columns={"orig_label": "nhãn gốc"}).to_markdown(index=False, disable_numparse=True) + "\n\n"
    txt += ("- Ô: số câu (% theo hàng, có trọng số tầng N/n, tức tỉ lệ ước lượng trên toàn test trong lớp gốc đó).\n"
            "- A+B: phân tích chính; C chỉ để kiểm tra độ vững (Sai khác 2026-12-01 07:57). n_weighted trong CSV = số câu test ước lượng.\n")
    (out_dir / "T20e_relabel2_transitions.md").write_text(txt, encoding="utf-8")
    print(f"-> {out_dir / 'T20e_relabel2_transitions.csv'} ({len(df)} dòng)")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, choices=[1, 2], default=1)
    ap.add_argument("--annotators", choices=["AB", "ABC"], default="AB", help="ABC: chỉ với --round 2; kiểm tra độ vững với người gán C -> T20d")
    ap.add_argument("--filled_dir", default=None, help="Mặc định paper_assets/relabel/filled")
    ap.add_argument("--out_dir", default=None, help="Mặc định paper_assets/revision")
    ap.add_argument("--relabel_source", choices=["auto", "xlsx", "csv"], default="auto",
                    help="csv: đọc relabel/round{1,2}_labels.csv (bản phát hành); auto: xlsx nếu có paper_assets/relabel/relabel_key.xlsx, ngược lại csv")
    ap.add_argument("--relabel_dir", default="relabel", help="thư mục chứa round{1,2}_labels.csv (tương đối với thư mục gốc)")
    ap.add_argument("--r1_version", choices=["official", "v1512"], default="official", help="đợt 1: phiếu A chính thức hay bản 15:12 UTC (độ nhạy)")
    ap.add_argument("--export_relabel_csv", action="store_true", help="sinh relabel/round{1,2}_labels.csv từ .xlsx rồi thoát")
    a = ap.parse_args()
    root = project_root()
    src = a.relabel_source if a.relabel_source != "auto" else ("xlsx" if (root / "paper_assets" / "relabel" / "relabel_key.xlsx").exists() else "csv")
    SRC.update(mode=src, relabel_dir=str(root / a.relabel_dir), r1_version=a.r1_version)
    filled = Path(a.filled_dir) if a.filled_dir else root / "paper_assets" / "relabel" / "filled"
    out = Path(a.out_dir) if a.out_dir else root / "paper_assets" / "revision"
    if a.export_relabel_csv:
        export_relabel_csv(root, filled, root / a.relabel_dir)
        sys.exit(0)
    if src == "xlsx" and not filled.exists():
        sys.exit(f"Chưa có thư mục {filled} - hãy chép 2 phiếu đã điền vào đó.")
    if a.annotators == "ABC":
        if a.round != 2:
            sys.exit("--annotators ABC chỉ dùng với --round 2.")
        bad = round2_abc(root, filled, out)
    else:
        bad = round1(root, filled, out) if a.round == 1 else round2(root, filled, out)
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
