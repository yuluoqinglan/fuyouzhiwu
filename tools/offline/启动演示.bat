@echo off
title 指纹活体检测 · 离线演示
cd /d "%~dp0"
chcp 936 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0server.ps1" %*
if errorlevel 1 pause