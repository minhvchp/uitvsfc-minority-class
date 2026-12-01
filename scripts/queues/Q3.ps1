# Q3.ps1 — REVISION_PLAN R3, ưu tiên P3
# Nội dung: động theo R1 e-f (CHỈ chạy sau khi Q1_B và Q2_A xong): lr tốt nhất ≠ 2e-5 -> CE+CB seed 42-46; γ/β tốt nhất ≠ mặc định -> seed 45, 46
# Ước lượng: tuỳ giờ nếu chạy 1 mình GPU (60% thời gian RTX 4060); chạy song song 2 hàng đợi thì mỗi hàng chậm hơn.
#
# Chạy (từ thư mục gốc project):
#     powershell -ExecutionPolicy Bypass -File scripts\queues\Q3.ps1
#     powershell -ExecutionPolicy Bypass -File scripts\queues\Q3.ps1 -NoConfirm   # bỏ bước hỏi Enter
# Ngắt giữa chừng (Ctrl+C) rồi chạy lại đúng lệnh: run đã finished tự bỏ qua, run dở tự resume từ last.pt.
# KHÔNG sửa file .py trong src/ scripts/ khi hàng đợi đang chạy (code_hash sẽ đổi giữa các run).
param([switch]$NoConfirm, [switch]$DebugRun)  # -DebugRun: chỉ để tự kiểm (--debug, runs\_debug)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$env:CUDA_VISIBLE_DEVICES = "0"
$Q = "Q3"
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
    Write-Host "===== $Q : logit adjustment cho run CE mới (không ghi đè run ảo cũ) =====" -ForegroundColor Cyan
    & $py -B scripts\06_posthoc_logit_adjust.py @rd
    Write-Host "===== $Q : check_leakage -> paper_assets\revision\leakage_$Q =====" -ForegroundColor Cyan
    & $py -B scripts\check_leakage.py @rd --out_dir $leak
    Write-Host "===== $Q : XONG =====" -ForegroundColor Green
} finally {
    Stop-Transcript | Out-Null
}
