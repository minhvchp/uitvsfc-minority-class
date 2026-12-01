"""BƯỚC 8 (mục 8.3): Kiểm định ý nghĩa thống kê so với CE.

**Bootstrap gộp seed (T6, cột `delta_macro_f1_mean`/`ci95_*`/`p_value_bootstrap`):**
Với mỗi lần b = 1..1000: chọn MỘT bộ chỉ số `I_b` (lấy mẫu có hoàn lại trong
0..n_test-1, n_test=3166), DÙNG CHUNG `I_b` đó cho MỌI seed (vì cả 3 seed cùng
đánh giá trên ĐÚNG 1 tập test, cùng thứ tự `idx` - xem check_leakage.py mục 7).
Δ_b = trung bình qua seed của [macro-F1(phương pháp_s, I_b) - macro-F1(CE_s, I_b)].
CI 95% = phân vị [2,5%, 97,5%] của {Δ_b}; p = 2·min(P(Δ_b≤0), P(Δ_b≥0)), tối đa 1.
RNG cố định seed=12345 (1 instance duy nhất, chạy tuần tự qua mọi dòng - xem
`RNG_POOLED_SEED`). Cách này KHÁC với việc gộp toàn bộ ~9498 câu (3 seed × 3166)
thành một "pool" phẳng rồi resample độc lập (cách cũ) - cách cũ coi seed và câu
là cùng 1 loại đơn vị lấy mẫu, làm CI rộng hơn mức cần thiết vì mỗi lần resample
có thể vô tình lấy nhiều/ít từ seed này hơn seed khác.

**Bootstrap riêng từng seed (T6b):** không đổi - mỗi seed tự resample 1000 lần
trên đúng n_test câu của seed đó (độc lập hoàn toàn với các seed khác).

**Approximate randomization ghép cặp (T6, cột `delta_observed`/`p_rand`):**
10.000 hoán vị mức câu trên dữ liệu đã gộp (nối) qua seed - với mỗi câu, tung
đồng xu đổi dự đoán CE<->phương pháp, tính lại Δ, so với Δ thật. p = (số hoán vị
có |Δ|≥|Δ quan sát| + 1)/(10.000+1). McNemar (cột `mcnemar_p_acc_s*`) kiểm định
**accuracy** (đúng/sai từng câu), KHÁC với 2 phép trên (macro-F1) - không thay
thế cho nhau.

**Hiệu chỉnh Holm-Bonferroni** (`p_holm`/`p_rand_holm`): tính qua TOÀN BỘ các
dòng của bảng, NGOẠI TRỪ các dòng có Δ LUÔN bằng 0 ở MỌI seed (ví dụ
`logit_adjust` đơn nhiệm cảm xúc có τ=0 ở cả 3 seed => dự đoán giống hệt CE) -
các dòng này không mang thông tin kiểm định nên không tính vào họ hiệu chỉnh
(số phép kiểm định thật sự `m` ghi trong ghi chú bảng).

`--selftest`: so 1 run với CHÍNH NÓ bằng cả bootstrap gộp seed và permutation,
kỳ vọng Δ=0, CI=[0,0], p=1 - PASS/FAIL in ra, không ghi file.

Sau khi ghi T6/T6b (chế độ thường, không `--selftest`), script TỰ KIỂM thêm 2
mục và in kết quả: (ii) CI gộp có hẹp hơn trung bình CI 3 seed hay không (mọi
dòng); (iii) bootstrap và randomization có cùng kết luận ở ngưỡng p<0,05 hay
không (từng dòng, liệt kê bất đồng nếu có).

Đầu ra:
    paper_assets/tables/T6_significance.csv/.md
    paper_assets/tables/T6b_significance_per_seed.csv/.md

Cách chạy:
    python scripts/07_significance.py
    python scripts/07_significance.py --runs_dir runs/_debug   # tự kiểm
    python scripts/07_significance.py --selftest                # kiểm tra nội bộ (i)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import f1_score

from src.config import project_root
from src.evaluation.aggregate import discover_runs, group_by
from src.utils.logging_utils import get_logger

logger = get_logger("significance")

N_BOOT = 1000
N_PERM = 10000
RNG_POOLED_SEED = 12345     # bootstrap gộp seed (T6) - 1 instance duy nhất, cố định
RNG_PERSEED_SEED = 67890    # bootstrap riêng từng seed (T6b) - 1 instance duy nhất, cố định
RNG_PERM_SEED = 54321       # approximate randomization - 1 instance duy nhất, cố định
P_BOOT_FLOOR = 2.0 / N_BOOT    # = 0,002: giá trị p khác-0 nhỏ nhất có thể đạt với 1000 lần lấy mẫu
P_PERM_FLOOR = 1.0 / (N_PERM + 1)


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """McNemar trên 'đúng/sai mỗi câu' (accuracy), KHÔNG phải macro-F1."""
    b_only = int(((~correct_a) & correct_b).sum())
    a_only = int((correct_a & (~correct_b)).sum())
    n = a_only + b_only
    if n == 0:
        return {"n_discordant": 0, "mcnemar_stat": 0.0, "mcnemar_p": 1.0}
    if n < 25:
        p = binomtest(min(a_only, b_only), n, 0.5).pvalue
        stat = float("nan")
    else:
        stat = (abs(a_only - b_only) - 1) ** 2 / n
        p = 1 - chi2.cdf(stat, df=1)
    return {"n_discordant": n, "mcnemar_stat": stat, "mcnemar_p": p}


def paired_bootstrap_deltas_one_seed(y_true, y_ce, y_method, label_names, rng, n_boot=N_BOOT) -> np.ndarray:
    """1 seed: `idx` CHUNG cho CE và phương pháp ở mỗi lần b (T6b)."""
    n = len(y_true)
    k = len(label_names)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        f1_ce = f1_score(y_true[idx], y_ce[idx], average="macro", labels=list(range(k)), zero_division=0)
        f1_m = f1_score(y_true[idx], y_method[idx], average="macro", labels=list(range(k)), zero_division=0)
        deltas[i] = f1_m - f1_ce
    return deltas


def paired_bootstrap_deltas_pooled_seeds(pairs: list[tuple], label_names: list[int], n_test: int, rng, n_boot=N_BOOT) -> np.ndarray:
    """Gộp seed: 1 bộ chỉ số I_b DÙNG CHUNG cho mọi seed ở mỗi lần b; Δ_b = trung
    bình qua seed của [f1(method_s, I_b) - f1(ce_s, I_b)]. `pairs` = list các
    (seed, y_true, y_ce, y_m), mỗi mảng dài n_test (cùng 1 tập test, cùng thứ tự idx)."""
    k = len(label_names)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_test, n_test)
        per_seed = []
        for _seed, y_true, y_ce, y_m in pairs:
            f1_ce = f1_score(y_true[idx], y_ce[idx], average="macro", labels=list(range(k)), zero_division=0)
            f1_m = f1_score(y_true[idx], y_m[idx], average="macro", labels=list(range(k)), zero_division=0)
            per_seed.append(f1_m - f1_ce)
        deltas[b] = sum(per_seed) / len(per_seed)
    return deltas


def permutation_pvalue(y_true, y_ce, y_method, label_names, n_perm, rng) -> tuple[float, float]:
    """Approximate randomization ghép cặp, mức câu. p = (số hoán vị có |Δ|>=|Δ
    quan sát| + 1) / (n_perm + 1)."""
    k = len(label_names)
    f1_ce_obs = f1_score(y_true, y_ce, average="macro", labels=list(range(k)), zero_division=0)
    f1_m_obs = f1_score(y_true, y_method, average="macro", labels=list(range(k)), zero_division=0)
    observed = f1_m_obs - f1_ce_obs
    abs_obs = abs(observed)
    n = len(y_true)
    count_ge = 0
    for _ in range(n_perm):
        swap = rng.random(n) < 0.5
        a = np.where(swap, y_method, y_ce)
        b = np.where(swap, y_ce, y_method)
        f1_a = f1_score(y_true, a, average="macro", labels=list(range(k)), zero_division=0)
        f1_b = f1_score(y_true, b, average="macro", labels=list(range(k)), zero_division=0)
        if abs(f1_a - f1_b) >= abs_obs - 1e-12:
            count_ge += 1
    p = (count_ge + 1) / (n_perm + 1)
    return float(observed), float(p)


def bootstrap_pvalue(deltas: np.ndarray) -> float:
    """p = 2*min(P(Δ≤0), P(Δ≥0)) (hai phía)."""
    return float(min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())))


def holm_bonferroni(pvalues: list[float]) -> list[float]:
    """Hiệu chỉnh Holm-Bonferroni (step-down), đơn điệu không giảm theo thứ hạng."""
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        p_adj = pvalues[idx] * (m - rank)
        running_max = max(running_max, min(1.0, p_adj))
        adjusted[idx] = running_max
    return adjusted


def format_p(p, floor: float, floor_label: str) -> str:
    if p is None or p != p:  # None hoặc NaN
        return "—"
    if p < floor:
        return floor_label
    return f"{p:.4f}".replace(".", ",")


def _collect_pairs(group, ce_by_seed, method_by_seed, task):
    """-> list[(seed, y_true, y_ce, y_m)] cho 1 (arch, model, loss, task)."""
    out = []
    common_seeds = sorted(set(ce_by_seed) & set(method_by_seed))
    for seed in common_seeds:
        ce_run, method_run = ce_by_seed[seed], method_by_seed[seed]
        ce_pred = ce_run.predictions("test")
        method_pred = method_run.predictions("test")
        if ce_pred is None or method_pred is None:
            continue
        merged = ce_pred.merge(method_pred, on="idx", suffixes=("_ce", "_m"))
        true_col, ce_col, m_col = f"true_{task}_ce", f"pred_{task}_ce", f"pred_{task}_m"
        if true_col not in merged.columns:
            true_col = f"true_{task}"
        if true_col not in merged.columns or ce_col not in merged.columns or m_col not in merged.columns:
            continue
        y_true = merged[true_col].to_numpy()
        y_ce = merged[ce_col].to_numpy()
        y_m = merged[m_col].to_numpy()
        out.append((seed, y_true, y_ce, y_m))
    return out


def run_selftest(root: Path, runs_dir: Path) -> None:
    runs = discover_runs(runs_dir)
    # Loại 'visobert' cũ (tokenizer transformers tự chuyển đổi SAI, xem docs/PROGRESS.md) -
    # 'visobert-spm' (SentencePiece gốc, đã sửa) thay thế hoàn toàn trong mọi bảng/kiểm định
    # chính; 'visobert' cũ chỉ còn dùng làm đối chứng ở T10 (make_tables.py), KHÔNG vào T6.
    runs = [r for r in runs if not r.model.startswith("tfidf-") and r.model != "visobert"]
    ce_runs = [r for r in runs if r.loss == "ce" and r.arch == "multitask"]
    if not ce_runs:
        print("SELFTEST: không có run multitask/ce nào để kiểm, bỏ qua.")
        return
    model = ce_runs[0].model
    ce_by_seed = {r.seed: r for r in runs if r.arch == "multitask" and r.model == model and r.loss == "ce"}
    task = "sentiment"
    pairs = []
    for seed, r in sorted(ce_by_seed.items()):
        pred = r.predictions("test")
        y_true = pred[f"true_{task}"].to_numpy()
        y_ce = pred[f"pred_{task}"].to_numpy()
        pairs.append((seed, y_true, y_ce, y_ce))  # method == CE: so với CHÍNH NÓ
    n_test = len(pairs[0][1])
    y_true0 = pairs[0][1]
    k = int(max(a.max() for _, a, _, _ in pairs)) + 1
    label_names = list(range(k))

    print(f"SELFTEST dùng model={model}, task={task}, seeds={[s for s, *_ in pairs]}, n_test={n_test}")

    rng = np.random.default_rng(RNG_POOLED_SEED)
    deltas = paired_bootstrap_deltas_pooled_seeds(pairs, label_names, n_test, rng)
    n_nonzero = int((deltas != 0).sum())
    print(f"(i) Bootstrap GỘP SEED: run vs CHÍNH NÓ -> {n_nonzero}/{N_BOOT} lần Δ != 0 (kỳ vọng 0/{N_BOOT}).")
    print(f"    mean(Δ)={deltas.mean():.10f}, CI95=[{np.percentile(deltas, 2.5):.10f}, {np.percentile(deltas, 97.5):.10f}] (kỳ vọng 0, [0, 0]).")
    assert n_nonzero == 0 and deltas.mean() == 0.0 and np.percentile(deltas, 2.5) == 0.0 and np.percentile(deltas, 97.5) == 0.0, \
        "LỖI: self-comparison (bootstrap gộp seed) không ra toàn 0!"

    seed0, y_true0, y_ce0, _ = pairs[0]
    rng2 = np.random.default_rng(RNG_PERM_SEED)
    obs, p_rand = permutation_pvalue(y_true0, y_ce0, y_ce0, label_names, 500, rng2)
    print(f"    Permutation (seed={seed0}): run vs CHÍNH NÓ -> Δ quan sát={obs:.10f} (kỳ vọng 0), p={p_rand:.4f} (kỳ vọng 1.0).")
    assert obs == 0.0

    other = next((r2 for r2 in runs if r2.arch == "multitask" and r2.model == model and r2.loss not in ("ce", "logit_adjust")), None)
    if other is not None:
        loss = other.loss
        method_by_seed = {r2.seed: r2 for r2 in runs if r2.arch == "multitask" and r2.model == model and r2.loss == loss}
        common = sorted(set(ce_by_seed) & set(method_by_seed))
        print(f"(i, phụ) Ghép seed cho loss='{loss}', arch=multitask, model={model}:")
        for s in common:
            ok = "OK (cùng seed)" if ce_by_seed[s].seed == method_by_seed[s].seed else "LỖI"
            print(f"    seed={s}: CE run='{ce_by_seed[s].run_name}' <-> {loss} run='{method_by_seed[s].run_name}' {ok}")
    print("SELFTEST: PASS.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs")
    parser.add_argument("--selftest", action="store_true", help="Chạy kiểm tra nội bộ (i) rồi thoát, không ghi file.")
    args = parser.parse_args()

    root = project_root()
    runs_dir = root / args.runs_dir

    if args.selftest:
        run_selftest(root, runs_dir)
        return

    runs = discover_runs(runs_dir)
    # Loại 'visobert' cũ (tokenizer transformers tự chuyển đổi SAI, xem docs/PROGRESS.md) -
    # 'visobert-spm' (SentencePiece gốc, đã sửa) thay thế hoàn toàn trong T6; 'visobert' cũ
    # chỉ còn dùng làm đối chứng ở T10 (make_tables.py).
    runs = [r for r in runs if not r.model.startswith("tfidf-") and r.model != "visobert"]

    by_arch_model = group_by(runs, ("arch", "model"))
    rows = []
    per_seed_rows = []
    seed_cols: set[int] = set()
    rng_pooled = np.random.default_rng(RNG_POOLED_SEED)
    rng_perm = np.random.default_rng(RNG_PERM_SEED)
    rng_perseed = np.random.default_rng(RNG_PERSEED_SEED)

    for (arch, model), group in sorted(by_arch_model.items()):
        ce_by_seed = {r.seed: r for r in group if r.loss == "ce"}
        if not ce_by_seed:
            continue
        other_losses = sorted({r.loss for r in group if r.loss != "ce"})
        tasks_for_arch = ["sentiment", "topic"] if arch == "multitask" else [arch]

        for loss in other_losses:
            method_by_seed = {r.seed: r for r in group if r.loss == loss}

            for task in tasks_for_arch:
                pairs = _collect_pairs(group, ce_by_seed, method_by_seed, task)
                if not pairs:
                    continue
                n_test_vals = {len(y_true) for _, y_true, _, _ in pairs}
                if len(n_test_vals) != 1:
                    logger.warning("[%s/%s] %s (%s): các seed có kích thước test KHÁC NHAU (%s) - bỏ qua bootstrap gộp seed (cần cùng 1 tập test cho mọi seed).", arch, model, loss, task, n_test_vals)
                    continue
                n_test = next(iter(n_test_vals))

                label_names = list(range(int(max(max(y_true.max(), y_ce.max(), y_m.max()) for _, y_true, y_ce, y_m in pairs)) + 1))
                is_trivial_zero = all(np.array_equal(y_ce, y_m) for _, _, y_ce, y_m in pairs)

                mcnemar_by_seed: dict[int, float] = {}
                used_seeds = []
                y_true_all, y_ce_all, y_m_all = [], [], []
                for seed, y_true, y_ce, y_m in pairs:
                    used_seeds.append(seed)
                    seed_cols.add(seed)
                    y_true_all.append(y_true); y_ce_all.append(y_ce); y_m_all.append(y_m)
                    mc = mcnemar(y_ce == y_true, y_m == y_true)
                    mcnemar_by_seed[seed] = mc["mcnemar_p"]

                    # (c) T6b: bootstrap riêng seed này (độc lập, không gộp). 1 instance rng_perseed
                    # duy nhất (seed cố định RNG_PERSEED_SEED), chạy tuần tự qua mọi (dòng, seed)
                    # theo đúng thứ tự xử lý - tái lập được toàn bộ bằng cách chạy lại script.
                    deltas_one = paired_bootstrap_deltas_one_seed(y_true, y_ce, y_m, label_names, rng_perseed)
                    s_mean = float(deltas_one.mean())
                    s_lo, s_hi = np.percentile(deltas_one, [2.5, 97.5])
                    per_seed_rows.append({
                        "arch": arch, "model": model, "loss": loss, "task": task, "seed": seed,
                        "n": len(y_true),
                        "delta_macro_f1_mean": round(s_mean, 4),
                        "ci95_lo": round(float(s_lo), 4), "ci95_hi": round(float(s_hi), 4),
                        "ci_width": round(float(s_hi - s_lo), 4),
                        "p_value_bootstrap": round(bootstrap_pvalue(deltas_one), 4),
                    })

                # (T6) bootstrap GỘP SEED - 1 bộ chỉ số dùng chung cho mọi seed mỗi lần b.
                deltas_pooled = paired_bootstrap_deltas_pooled_seeds(pairs, label_names, n_test, rng_pooled)
                mean_delta = float(deltas_pooled.mean())
                ci_lo, ci_hi = np.percentile(deltas_pooled, [2.5, 97.5])
                n_boot_zero = int((deltas_pooled == 0).sum())
                assert n_boot_zero <= N_BOOT
                p_value = bootstrap_pvalue(deltas_pooled)

                # (d) approximate randomization trên dữ liệu đã nối qua seed.
                y_true_cat = np.concatenate(y_true_all)
                y_ce_cat = np.concatenate(y_ce_all)
                y_m_cat = np.concatenate(y_m_all)
                delta_observed, p_rand = permutation_pvalue(y_true_cat, y_ce_cat, y_m_cat, label_names, N_PERM, rng_perm)

                row = {
                    "arch": arch, "model": model, "loss": loss, "task": task, "n_seeds": len(used_seeds),
                    "n_test": n_test,
                    "delta_macro_f1_mean": round(mean_delta, 4),
                    "ci95_lo": round(float(ci_lo), 4), "ci95_hi": round(float(ci_hi), 4),
                    "p_value_bootstrap": round(p_value, 4),
                    "n_boot_zero": n_boot_zero,
                    "delta_observed": round(delta_observed, 4),
                    "p_rand": round(p_rand, 4),
                    "is_trivial_zero": is_trivial_zero,
                }
                for seed in used_seeds:
                    row[f"mcnemar_p_acc_s{seed}"] = round(mcnemar_by_seed[seed], 4)
                rows.append(row)
                logger.info(
                    "[%s/%s] %s vs ce (%s): Δ(gộp seed)=%.4f (CI95 [%.4f, %.4f], p_boot=%.4f, n0=%d) | "
                    "Δ thật=%.4f, p_rand=%.4f%s | n_seed=%d",
                    arch, model, loss, task, mean_delta, ci_lo, ci_hi, p_value, n_boot_zero,
                    delta_observed, p_rand, " [TRIVIAL Δ≡0]" if is_trivial_zero else "", len(used_seeds),
                )

    if not rows:
        logger.warning(
            "Không có đủ cặp (phương pháp, ce) cùng arch/model/seed để kiểm định trong %s. "
            "Cần ít nhất 1 seed CE và 1 seed cùng phương pháp khác đã finished.", runs_dir,
        )
        return

    # Holm-Bonferroni qua các dòng KHÔNG trivial (Δ luôn 0 không mang thông tin kiểm định).
    nontrivial_idx = [i for i, r in enumerate(rows) if not r["is_trivial_zero"]]
    m_tests = len(nontrivial_idx)
    holm_boot_vals = holm_bonferroni([rows[i]["p_value_bootstrap"] for i in nontrivial_idx])
    holm_rand_vals = holm_bonferroni([rows[i]["p_rand"] for i in nontrivial_idx])
    for i, r in enumerate(rows):
        r["p_holm"] = None
        r["p_rand_holm"] = None
    for pos, i in enumerate(nontrivial_idx):
        rows[i]["p_holm"] = round(holm_boot_vals[pos], 4)
        rows[i]["p_rand_holm"] = round(holm_rand_vals[pos], 4)

    seed_cols_sorted = sorted(seed_cols)
    base_cols = ["arch", "model", "loss", "task", "n_seeds", "n_test", "delta_macro_f1_mean", "ci95_lo", "ci95_hi",
                 "p_value_bootstrap", "n_boot_zero", "p_holm", "delta_observed", "p_rand", "p_rand_holm", "is_trivial_zero"]
    mcnemar_cols = [f"mcnemar_p_acc_s{s}" for s in seed_cols_sorted]
    all_cols = base_cols + mcnemar_cols

    df = pd.DataFrame(rows).reindex(columns=all_cols)
    df = df.sort_values(["arch", "model", "loss", "task"]).reset_index(drop=True)

    out_dir = root / "paper_assets" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "T6_significance.csv"
    out_md = out_dir / "T6_significance.md"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    md_df = df.copy()
    md_df["p_value_bootstrap"] = md_df["p_value_bootstrap"].map(lambda p: format_p(p, P_BOOT_FLOOR, "<0,002"))
    md_df["p_holm"] = md_df["p_holm"].map(lambda p: format_p(p, P_BOOT_FLOOR, "<0,002") if p is not None else "— (trivial)")
    md_df["p_rand"] = md_df["p_rand"].map(lambda p: format_p(p, P_PERM_FLOOR, "<0,0001"))
    md_df["p_rand_holm"] = md_df["p_rand_holm"].map(lambda p: format_p(p, P_PERM_FLOOR, "<0,0001") if p is not None else "— (trivial)")
    for col in mcnemar_cols:
        # Floor hiển thị 1e-4: McNemar (nhị thức chính xác hoặc chi-square) có thể cho p rất
        # nhỏ; trước đây floor=0.0 không bao giờ kích hoạt nên p làm tròn 0,0000 bị hiển thị
        # nguyên văn "0,0000" thay vì "<0,0001" - đã sửa.
        md_df[col] = md_df[col].map(lambda p: format_p(p, 1e-4, "<0,0001"))

    caption = "T6. Kiểm định ý nghĩa thống kê so với CE (bootstrap gộp seed + approximate randomization trên test; arch=multitask tách riêng Δ theo nhiệm vụ)"
    footnotes = (
        f"\n\n_Ghi chú: **Bootstrap gộp seed** (`delta_macro_f1_mean`/`ci95_*`/`p_value_bootstrap`): 1000 lần lấy "
        f"mẫu, mỗi lần dùng 1 bộ chỉ số `I_b` (lấy mẫu có hoàn lại trong 0..{rows[0]['n_test']-1}) CHUNG cho mọi "
        f"seed, Δ_b = trung bình qua seed của [f1(phương pháp,I_b) − f1(ce,I_b)]; RNG cố định seed="
        f"{RNG_POOLED_SEED}. `n_boot_zero` (≤1000) = số lần Δ_b đúng bằng 0. p nhỏ nhất hiển thị được là "
        f"'<0,002' (= 2/1000, độ phân giải tối đa với 1000 lần lấy mẫu). **Approximate randomization** "
        f"(`delta_observed`/`p_rand`): 10.000 hoán vị mức câu trên dữ liệu đã nối qua seed, p = (số hoán vị có "
        f"|Δ|≥|Δ quan sát| + 1)/(10.000+1), RNG cố định seed={RNG_PERM_SEED}, hiển thị tối thiểu '<0,0001'. "
        f"**`p_holm`/`p_rand_holm`**: hiệu chỉnh Holm-Bonferroni, tính qua **m={m_tests}** dòng KHÔNG trivial "
        f"(loại {len(rows) - m_tests} dòng có `is_trivial_zero=True` - Δ luôn bằng 0 ở MỌI seed, ví dụ "
        f"`logit_adjust` khi τ=0 ở cả 3 seed, không mang thông tin kiểm định). Cột `mcnemar_p_acc_s*` kiểm định "
        f"**accuracy** (đúng/sai từng câu) riêng từng seed - khác 2 phép trên, không dùng thay thế. Xem "
        f"`T6b_significance_per_seed.csv/.md` để biết kết quả bootstrap RIÊNG TỪNG SEED (RNG cố định seed="
        f"{RNG_PERSEED_SEED})._\n"
    )
    try:
        body = md_df.to_markdown(index=False)
    except ImportError:
        body = md_df.to_csv(index=False, sep="|")
    out_md.write_text(f"# {caption}\n\n{body}\n{footnotes}", encoding="utf-8")
    logger.info("Đã lưu %s và .md", out_csv)

    # (c) T6b.
    df_seed = pd.DataFrame(per_seed_rows).sort_values(["arch", "model", "loss", "task", "seed"]).reset_index(drop=True)
    out_csv2 = out_dir / "T6b_significance_per_seed.csv"
    out_md2 = out_dir / "T6b_significance_per_seed.md"
    df_seed.to_csv(out_csv2, index=False, encoding="utf-8-sig")
    md_df2 = df_seed.copy()
    md_df2["p_value_bootstrap"] = md_df2["p_value_bootstrap"].map(lambda p: format_p(p, P_BOOT_FLOOR, "<0,002"))
    caption2 = "T6b. Bootstrap RIÊNG TỪNG SEED (độc lập, không gộp seed - phụ lục cho T6)"
    footnote2 = (
        f"\n\n_Mỗi dòng: 1000 lần lấy mẫu lại ĐỘC LẬP trên đúng 1 seed (n câu test của seed đó), RNG cố định "
        f"seed={RNG_PERSEED_SEED}. CI rộng hơn T6 (đã gộp qua seed) vì KHÔNG có hiệu ứng trung bình hoá qua "
        f"seed. Dùng bảng này để xem từng seed riêng có cùng chiều (dấu Δ) hay không._\n"
    )
    try:
        body2 = md_df2.to_markdown(index=False)
    except ImportError:
        body2 = md_df2.to_csv(index=False, sep="|")
    out_md2.write_text(f"# {caption2}\n\n{body2}\n{footnote2}", encoding="utf-8")
    logger.info("Đã lưu %s và .md", out_csv2)

    # ----- Tự kiểm (ii) + (iii), in kết quả ra log (không ghi file riêng). -----
    print("\n=== TỰ KIỂM (ii): độ rộng CI gộp (T6) so với TRUNG BÌNH độ rộng CI 3 seed (T6b) ===")
    seed_width_by_key: dict[tuple, list[float]] = {}
    for pr in per_seed_rows:
        key = (pr["arch"], pr["model"], pr["loss"], pr["task"])
        seed_width_by_key.setdefault(key, []).append(pr["ci95_hi"] - pr["ci95_lo"])
    n_violations = 0
    for r in rows:
        key = (r["arch"], r["model"], r["loss"], r["task"])
        widths = seed_width_by_key.get(key, [])
        if not widths:
            continue
        mean_seed_width = sum(widths) / len(widths)
        gop_width = r["ci95_hi"] - r["ci95_lo"]
        ok = gop_width <= mean_seed_width + 1e-9
        if not ok:
            n_violations += 1
            print(f"  VI PHẠM: {key} - CI gộp rộng {gop_width:.4f} > TB CI seed {mean_seed_width:.4f}")
    print(f"  Kết quả: {len(rows) - n_violations}/{len(rows)} dòng thoả CI_gộp <= TB(CI_3_seed); {n_violations} vi phạm.")

    print("\n=== TỰ KIỂM (iii): bootstrap vs randomization cùng kết luận ở ngưỡng p<0,05 (chưa hiệu chỉnh)? ===")
    n_disagree = 0
    for r in rows:
        sig_boot = r["p_value_bootstrap"] < 0.05
        sig_rand = r["p_rand"] < 0.05
        agree = sig_boot == sig_rand
        mark = "" if agree else "  <-- BẤT ĐỒNG"
        print(f"  {r['arch']}/{r['model']}/{r['loss']}/{r['task']}: p_boot={r['p_value_bootstrap']:.4f}({'*' if sig_boot else ' '}) "
              f"p_rand={r['p_rand']:.4f}({'*' if sig_rand else ' '}){mark}")
        if not agree:
            n_disagree += 1
    print(f"  Kết quả: {len(rows) - n_disagree}/{len(rows)} dòng cùng kết luận; {n_disagree} bất đồng.")


if __name__ == "__main__":
    main()
