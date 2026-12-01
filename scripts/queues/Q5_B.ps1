# Q5_B.ps1 — PROTOCOL_REVISION, Sai khác 2026-11-30 22:33: kết quả chính đồng nhất RTX 3090
# Nội dung: 24 run __hw3090 (seed 42-44, cấu hình chính, lr/γ/β mặc định): phobert-v2 multitask weighted_ce s43; phobert-v2 multitask oversample s43; phobert-v2 sentiment weighted_ce s42,44; phobert-v2 sentiment focal s42,43; phobert-v2 sentiment cb s42,44; phobert-v2 sentiment oversample s42,44; phobert-v2 topic weighted_ce s42,44; phobert-v2 topic focal s43; phobert-v2 topic cb s42,44; phobert-v2 topic oversample s43; xlmr multitask ce s44; xlmr multitask focal s43; xlmr multitask cb s42,43; visobert-spm multitask ce s42,44; visobert-spm multitask focal s43; visobert-spm multitask cb s44
# Ước lượng: ~3.4 giờ (phút đo trên RTX 3090 khi 2 hàng đợi chạy song song). Chạy song song với Q5_A trong terminal khác.
# Cuối hàng đợi: 06_posthoc_logit_adjust --suffix hw3090 (mọi run CE __hw3090 đã finished, kể cả XLM-R, ViSoBERT-spm; không ghi đè run ảo đã có) -> check_leakage.
#
# Chạy (từ thư mục gốc project):
#     powershell -ExecutionPolicy Bypass -File scripts\queues\Q5_B.ps1
#     powershell -ExecutionPolicy Bypass -File scripts\queues\Q5_B.ps1 -NoConfirm   # bỏ bước hỏi Enter
# Ngắt giữa chừng (Ctrl+C) rồi chạy lại đúng lệnh: run đã finished tự bỏ qua, run dở tự resume từ last.pt.
# KHÔNG sửa file .py trong src/ scripts/ khi hàng đợi đang chạy (code_hash sẽ đổi giữa các run).
param([switch]$NoConfirm, [switch]$DebugRun)  # -DebugRun: chỉ để tự kiểm (--debug, runs\_debug)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$env:CUDA_VISIBLE_DEVICES = "0"
$Q = "Q5_B"
$py = Join-Path $root ".venv\Scripts\python.exe"
$dbg = @(); $rd = @(); $leak = "paper_assets/revision/leakage_$Q"
if ($DebugRun) { $dbg = @("--debug"); $rd = @("--runs_dir", "runs/_debug"); $leak = "runs/_debug/_leakage_$Q" }
New-Item -ItemType Directory -Force (Join-Path $root "runs\queue_logs") | Out-Null
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
Start-Transcript -Path (Join-Path $root "runs\queue_logs\$($Q)_$ts.transcript.txt") | Out-Null
try {
    & $py -B scripts\protocol_log.py --verify
    if ($LASTEXITCODE -ne 0) { throw "Phần đã chốt của docs/PROTOCOL_REVISION.md bị thay đổi - dừng." }
    Write-Host "===== $Q : DRY RUN =====" -ForegroundColor Cyan
    & $py -B scripts\run_queue.py --queue $Q --dry_run @dbg
    if ($LASTEXITCODE -ne 0) { throw "dry_run của $Q lỗi hoặc chưa đủ dữ liệu (xem dòng ERROR ở trên) - dừng." }
    if (-not $NoConfirm) { Read-Host "Kiểm tra danh sách ở trên. Enter để CHẠY THẬT, Ctrl+C để huỷ" | Out-Null }
    Write-Host "===== $Q : CHẠY =====" -ForegroundColor Cyan
    & $py -B scripts\run_queue.py --queue $Q @dbg
    Write-Host "run_queue $Q exit=$LASTEXITCODE (1 = có run lỗi, xem runs\queue_$($Q)_*.log)"
    Write-Host "===== $Q : logit adjustment cho mọi run CE __hw3090 (không ghi đè run ảo đã có) =====" -ForegroundColor Cyan
    & $py -B scripts\06_posthoc_logit_adjust.py @rd --suffix hw3090
    Write-Host "===== $Q : check_leakage -> paper_assets\revision\leakage_$Q =====" -ForegroundColor Cyan
    & $py -B scripts\check_leakage.py @rd --out_dir $leak
    Write-Host "===== $Q : XONG =====" -ForegroundColor Green
} finally {
    Stop-Transcript | Out-Null
}
