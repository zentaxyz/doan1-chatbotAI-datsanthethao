<#
.SYNOPSIS
    Launch ALObooking Chatbot Web Server on LAN (0.0.0.0:8000, 1 Uvicorn worker).
.DESCRIPTION
    Displays the machine's Private LAN IPv4 address so phones/laptops on the same Wi-Fi/LAN
    can connect immediately, while keeping Ollama (11434) and Redis (6379) bound to localhost.
#>
param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$lanIps = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object {
        $_.IPAddress -notlike "127.*" -and
        $_.IPAddress -notlike "169.254.*" -and
        $_.InterfaceAlias -notlike "*Loopback*"
    } |
    Select-Object -ExpandProperty IPAddress -Unique

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ALObooking SportAI - LAN Server (1 Worker, 0.0.0.0:$Port)" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Local  : http://127.0.0.1:$Port"
foreach ($ip in $lanIps) {
    Write-Host "LAN/VPN: http://${ip}:$Port" -ForegroundColor Yellow
}
Write-Host "Health : http://127.0.0.1:$Port/api/health"
Write-Host "Note   : Mo Windows Firewall TCP port $Port (Private) neu may khac chua vao duoc."
Write-Host "============================================================" -ForegroundColor Cyan

& "$ProjectRoot\.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port $Port --workers 1
