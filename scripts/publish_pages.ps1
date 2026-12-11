#!/usr/bin/env pwsh
<#
.SYNOPSIS
    把当前仓库推送到 GitHub，并给出 GitHub Pages 作品集链接。

.DESCRIPTION
    前置条件：已经在 GitHub 上建好一个**空仓库**（不要勾选 README / .gitignore / License）。

.EXAMPLE
    pwsh scripts/publish_pages.ps1
    pwsh scripts/publish_pages.ps1 -RepoUrl https://github.com/yuluoqinglan/fingerprint-liveness.git

.NOTES
    HTTPS 推送时会弹出登录窗口（Git Credential Manager），
    用浏览器登录 GitHub 授权即可，不需要手动输入 token。
#>
param(
    [string]$RepoUrl = "https://github.com/yuluoqinglan/fingerprint-liveness.git",
    [string]$Branch  = "main"
)

$ErrorActionPreference = "Stop"
$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8

# 本机 Git（MinGit）路径
$gitCmd = "D:\毕设代码\_tools\MinGit\cmd"
if (Test-Path $gitCmd) { $env:Path = "$gitCmd;" + $env:Path }
$git = "git"

$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    Write-Host "==> 仓库目录: $root" -ForegroundColor Cyan

    if (-not (Test-Path (Join-Path $root ".git"))) {
        throw "这里不是 git 仓库：请确认在 fingerprint-liveness 目录下运行。"
    }

    $current = (& $git rev-parse --abbrev-ref HEAD).Trim()
    if ($current -ne $Branch) {
        Write-Host "==> 当前分支 $current，重命名为 $Branch" -ForegroundColor Yellow
        & $git branch -M $Branch
    }

    $remotes = @(& $git remote)
    if ($remotes -contains "origin") {
        & $git remote set-url origin $RepoUrl
        Write-Host "==> 已更新 origin -> $RepoUrl" -ForegroundColor Cyan
    } else {
        & $git remote add origin $RepoUrl
        Write-Host "==> 已添加 origin -> $RepoUrl" -ForegroundColor Cyan
    }

    Write-Host "==> 开始推送（如弹出登录窗口，用 GitHub 账号授权即可）" -ForegroundColor Cyan
    & $git -c credential.helper=manager push -u origin $Branch

    # 推导 Pages 地址
    $m = [regex]::Match($RepoUrl, 'github\.com[/:](?<user>[^/]+)/(?<repo>[^/.]+)')
    if ($m.Success) {
        $user = $m.Groups['user'].Value
        $repo = $m.Groups['repo'].Value
        $site = "https://$user.github.io/$repo/"
        Write-Host ""
        Write-Host "==> 推送完成。" -ForegroundColor Green
        Write-Host "最后一步（只需点 3 下）：仓库 Settings -> Pages -> Source 选 'GitHub Actions'"
        Write-Host "等 1 分钟左右，作品集地址就是： $site" -ForegroundColor Green
    } else {
        Write-Host "==> 推送完成，但无法从 URL 推导 Pages 地址。" -ForegroundColor Yellow
    }
}
finally {
    Pop-Location
}
