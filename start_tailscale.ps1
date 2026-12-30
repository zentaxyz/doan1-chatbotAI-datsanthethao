<#
.SYNOPSIS
    Khoi chay SportAI Web Server cho nhieu thiet bi (laptop + dien thoai) qua Tailscale.
.EXAMPLE
    .\start_tailscale.ps1
    .\start_tailscale.ps1 -Port 8000
#>
param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$pythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    Write-Host "[ERROR] Khong tim thay $pythonExe. Hay tao .venv truoc." -ForegroundColor Red
    exit 1
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  SportAI Multi-Device Launcher (Tailscale / LAN)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Kiem tra Tailscale IPv4
$tailscaleIp = $null
if (Get-Command tailscale -ErrorAction SilentlyContinue) {
    try {
        $tailscaleIp = (tailscale ip -4 2>$null | Select-Object -First 1)
        if ($tailscaleIp) { $tailscaleIp = $tailscaleIp.Trim() }
    } catch {}
}

# 2. Kiem tra nhanh Ollama (cong 11434)
$ollamaOk = $false
try {
    $resp = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 -UseBasicParsing
    if ($resp.StatusCode -eq 200) { $ollamaOk = $true }
} catch {}

if ($ollamaOk) {
    Write-Host "[OK]   Ollama dang chay tai http://127.0.0.1:11434" -ForegroundColor Green
} else {
    Write-Host "[WARN] Khong thay Ollama tren cong 11434. Hay mo Ollama truoc khi chat." -ForegroundColor Yellow
}

# 3. Kiem tra nhanh Redis (cong 6379)
$redisOk = $false
try {
    $tcp = New-Object System.Net.Sockets.TcpClient
    $iar = $tcp.BeginConnect("127.0.0.1", 6379, $null, $null)
    if ($iar.AsyncWaitHandle.WaitOne(1000, $false) -and $tcp.Connected) {
        $redisOk = $true
    }
    $tcp.Close()
} catch {}

if ($redisOk) {
    Write-Host "[OK]   Redis dang chay tai 127.0.0.1:6379 (Session + L1/L2 Cache san sang)" -ForegroundColor Green
} else {
    Write-Host "[WARN] Redis chua bat tai 127.0.0.1:6379 (He thong se chay RAM fallback)" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Dia chi truy cap:" -ForegroundColor White
Write-Host "  - May nay (Local):     http://127.0.0.1:$Port" -ForegroundColor Gray
if ($tailscaleIp) {
    Write-Host "  - Tailscale (4+ may):  http://$tailscaleIp`:$Port" -ForegroundColor Green
} else {
    Write-Host "  - Tailscale:           Khong phat hien lenh 'tailscale' (xem IP 100.x.y.z trong Tailscale app)" -ForegroundColor Yellow
}
Write-Host ""
Write-Host "[TIP] Neu may khac khong vao duoc, mo Windows Firewall cho TCP port ${Port}:" -ForegroundColor DarkGray
Write-Host "      New-NetFirewallRule -DisplayName 'SportAI Web $Port' -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow" -ForegroundColor DarkGray
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

& $pythonExe -m uvicorn backend.main:app --host 0.0.0.0 --port $Port
