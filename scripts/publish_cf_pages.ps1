param(
    [string]$Project = "fingerprint-liveness",
    [string]$Dir = "",
    [string]$Branch = "main"
)

# 把 docs/site 发布到 Cloudflare Pages（免费、免备案，境内一般可直连）
# 用法：
#   1) 首次： npx wrangler login         # 会开浏览器授权
#   2) 发布： powershell -ExecutionPolicy Bypass -File scripts\publish_cf_pages.ps1
# 说明：本脚本只做"打包 + 推送"，登录态由 wrangler 自己保存。

$ErrorActionPreference = "Stop"
$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8

$repo = Split-Path -Parent $PSScriptRoot
if (-not $Dir) { $Dir = Join-Path $repo "docs\site" }
if (-not (Test-Path $Dir)) { Write-Host "找不到站点目录: $Dir" -ForegroundColor Red; exit 1 }
$Dir = (Resolve-Path $Dir).Path

Write-Host "站点目录 : $Dir"
Write-Host "项目名   : $Project"
Write-Host "分支     : $Branch"
Write-Host ""

$npx = Get-Command npx -ErrorAction SilentlyContinue
if (-not $npx) {
    Write-Host "未找到 npx，请先安装 Node.js（https://nodejs.org/）" -ForegroundColor Red
    exit 1
}

$size = (Get-ChildItem $Dir -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("待上传体积: {0:N1} MB" -f ($size / 1MB))
Write-Host "（若超过 25 MB，建议先按 docs/部署-境内可用方案.md 第 4.3 节做瘦身）" -ForegroundColor DarkGray
Write-Host ""

Push-Location $repo
try {
    & npx --yes wrangler@latest pages deploy $Dir --project-name $Project --branch $Branch --commit-dirty=true
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "发布失败。常见原因：" -ForegroundColor Yellow
        Write-Host "  1) 还没登录：先执行  npx wrangler login"
        Write-Host "  2) 项目不存在：先到 dash.cloudflare.com 建一个名为 $Project 的 Pages 项目"
        Write-Host "  3) 网络问题：wrangler 需要访问 api.cloudflare.com"
        exit $LASTEXITCODE
    }
    Write-Host ""
    Write-Host "发布成功，访问： https://$Project.pages.dev/" -ForegroundColor Green
    Write-Host "试跑页：        https://$Project.pages.dev/demo/" -ForegroundColor Green
}
finally {
    Pop-Location
}
