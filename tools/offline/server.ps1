param(
    [int]$Port = 0,
    [string]$Root = "",
    [switch]$Lan,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8

if (-not $Root) { $Root = Join-Path $PSScriptRoot "site" }
if (-not (Test-Path $Root)) { Write-Host "找不到站点目录: $Root" -ForegroundColor Red; exit 1 }
$Root = (Resolve-Path $Root).Path.TrimEnd('\')

function Get-FreePort {
    param([int]$Start = 8765)
    for ($p = $Start; $p -lt ($Start + 60); $p++) {
        $ok = $true
        try {
            $t = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $p)
            $t.Start(); $t.Stop()
        } catch { $ok = $false }
        if ($ok) { return $p }
    }
    throw "在 $Start-$($Start+60) 之间找不到空闲端口"
}

$port = if ($Port -gt 0) { $Port } else { Get-FreePort }
$hostName = if ($Lan) { "+" } else { "localhost" }

$listener = New-Object System.Net.HttpListener
$prefix = "http://$($hostName):$port/"
$listener.Prefixes.Add($prefix)
try { $listener.Start() } catch {
    Write-Host "端口 $port 监听失败：$($_.Exception.Message)" -ForegroundColor Red
    Write-Host "可换一个端口重试，例如：server.ps1 -Port 8899"
    exit 1
}

$mime = @{
    ".html" = "text/html; charset=utf-8"
    ".htm"  = "text/html; charset=utf-8"
    ".css"  = "text/css; charset=utf-8"
    ".js"   = "application/javascript; charset=utf-8"
    ".mjs"  = "application/javascript; charset=utf-8"
    ".json" = "application/json; charset=utf-8"
    ".txt"  = "text/plain; charset=utf-8"
    ".md"   = "text/plain; charset=utf-8"
    ".png"  = "image/png"
    ".jpg"  = "image/jpeg"
    ".jpeg" = "image/jpeg"
    ".gif"  = "image/gif"
    ".webp" = "image/webp"
    ".svg"  = "image/svg+xml"
    ".ico"  = "image/x-icon"
    ".wasm" = "application/wasm"
    ".onnx" = "application/octet-stream"
    ".woff" = "font/woff"
    ".woff2"= "font/woff2"
}

$url = "http://localhost:$port/"
Write-Host ""
Write-Host "  ┌──────────────────────────────────────────────┐" -ForegroundColor DarkGray
Write-Host "  │  指纹活体检测 · 离线演示服务                  │" -ForegroundColor Green
Write-Host "  └──────────────────────────────────────────────┘" -ForegroundColor DarkGray
Write-Host "   作品集首页 : $url" -ForegroundColor Cyan
Write-Host "   浏览器试跑 : ${url}demo/" -ForegroundColor Cyan
Write-Host "   站点目录   : $Root"
Write-Host "   关闭本窗口（或按 Ctrl+C）即可停止服务" -ForegroundColor DarkGray
Write-Host ""

if (-not $NoBrowser) { Start-Process $url }

while ($listener.IsListening) {
    $ctx = $null
    try { $ctx = $listener.GetContext() } catch { break }
    $req = $ctx.Request
    $res = $ctx.Response
    try {
        $noBody = ($req.HttpMethod -eq "HEAD")   # HEAD 请求不能写 body，否则 HttpListener 抛 ProtocolViolationException
        $rel = [System.Uri]::UnescapeDataString($req.Url.AbsolutePath).TrimStart('/')
        if ([string]::IsNullOrWhiteSpace($rel)) { $rel = "index.html" }
        $rel = $rel -replace '/', '\'

        $full = Join-Path $Root $rel
        if (Test-Path $full -PathType Container) { $full = Join-Path $full "index.html" }

        if (-not (Test-Path $full -PathType Leaf)) {
            $res.StatusCode = 404
            $res.ContentType = "text/plain; charset=utf-8"
            $body = [Text.Encoding]::UTF8.GetBytes("404 Not Found: /$($req.Url.AbsolutePath)")
            $res.ContentLength64 = $body.Length
            if (-not $noBody) { $res.OutputStream.Write($body, 0, $body.Length) }
        }
        else {
            $real = (Resolve-Path $full).Path
            if (-not $real.StartsWith($Root, [StringComparison]::OrdinalIgnoreCase)) {
                $res.StatusCode = 403
                $res.ContentType = "text/plain; charset=utf-8"
                $body = [Text.Encoding]::UTF8.GetBytes("403 Forbidden")
                $res.ContentLength64 = $body.Length
                if (-not $noBody) { $res.OutputStream.Write($body, 0, $body.Length) }
            }
            else {
                $ext = [IO.Path]::GetExtension($real).ToLower()
                $ct = if ($mime.ContainsKey($ext)) { $mime[$ext] } else { "application/octet-stream" }
                $bytes = [IO.File]::ReadAllBytes($real)
                $res.ContentType = $ct
                $res.ContentLength64 = $bytes.Length
                $res.Headers.Add("Cache-Control", "no-cache")
                if (-not $noBody) { $res.OutputStream.Write($bytes, 0, $bytes.Length) }
            }
        }
    }
    catch {
        try {
            $res.StatusCode = 500
            $res.ContentType = "text/plain; charset=utf-8"
            $body = [Text.Encoding]::UTF8.GetBytes("500 " + $_.Exception.Message)
            $res.ContentLength64 = $body.Length
            $res.OutputStream.Write($body, 0, $body.Length)
        } catch { }
    }
    finally {
        try { $res.OutputStream.Close() } catch { }
    }
}

$listener.Stop()
$listener.Close()
Write-Host "服务已停止。" -ForegroundColor DarkGray
