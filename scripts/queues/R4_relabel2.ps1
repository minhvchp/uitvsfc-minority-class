# R4_relabel2.ps1 — chạy lại PHẦN ĐỢT 2 của R4 khi đã có 2 phiếu relabel2 đã điền.
# Bản phát hành: nhãn đọc từ relabel/round1_labels.csv, relabel/round2_labels.csv (--relabel_source csv; không có phiếu .xlsx).
# Chạy (từ thư mục gốc project):
#     powershell -ExecutionPolicy Bypass -File scripts\queues\R4_relabel2.ps1
# Làm: kiểm SHA-256 protocol -> 08c --round 2 (relabel2_analysis.csv, relabel2_sensitivity*.csv) -> T20/T20b -> F11.
# Chỉ đọc runs/; chỉ ghi paper_assets/revision/.
param([string]$FilledDir = "", [string]$RevDir = "paper_assets/revision", [switch]$NoZip)  # 2 tham số đầu chỉ để tự kiểm
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $root ".venv\Scripts\python.exe"
function Invoke-Step([string]$name, [string[]]$cmd) {
    Write-Host "===== $name =====" -ForegroundColor Cyan
    & $py -B @cmd
    if ($LASTEXITCODE -ne 0) { throw "$name lỗi (exit $LASTEXITCODE) - dừng." }
}
Invoke-Step "Kiểm SHA-256 PROTOCOL_REVISION" @("scripts\protocol_log.py", "--verify")
$fd = @(); if ($FilledDir) { $fd = @("--filled_dir", $FilledDir) }
Invoke-Step "08c đợt 2" (@("scripts\08c_relabel_analysis.py", "--round", "2", "--relabel_source", "csv", "--out_dir", $RevDir) + $fd)
Invoke-Step "T20 / T20b" @("scripts\14_revision_tables.py", "--only", "T20", "--relabel_source", "csv", "--out_dir", $RevDir)
Invoke-Step "F11" @("scripts\15_revision_figures.py", "--only", "F11", "--rev_dir", $RevDir)
Write-Host "===== XONG: xem $RevDir\T20_relabel.md, T20b_relabel2_sensitivity.md, figures\F11_relabel.png =====" -ForegroundColor Green
