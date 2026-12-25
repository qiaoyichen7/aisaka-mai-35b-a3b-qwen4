@echo off
chcp 65001 >nul
title Mai Qwen4 Q4

rem ============================================================
rem  可按需修改下面几个路径；或复制 local_config.example.bat 为
rem  local_config.bat，在里面覆盖同名变量（该文件已被 .gitignore 忽略）
rem ============================================================
set "LLAMA_BIN=%USERPROFILE%\llama.cpp\llama-server.exe"
set "BASE=%~dp0..\models\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
set "LORA=%~dp0..\models\qwen4_mai_lora_qkv_gate.gguf"
set "PORT=8089"
if exist "%~dp0local_config.bat" call "%~dp0local_config.bat"
if defined BASE_Q4 set "BASE=%BASE_Q4%"

if not exist "%LLAMA_BIN%" (
  echo [ERROR] 找不到 llama-server.exe: %LLAMA_BIN%
  echo 请编辑 %~nx0 顶部的 LLAMA_BIN / BASE / LORA 三个路径。
  pause
  exit /b 1
)
if not exist "%BASE%" (
  echo [ERROR] 找不到基座 GGUF 第一分片: %BASE%
  echo 请编辑 %~nx0 顶部的 BASE 路径。
  pause
  exit /b 1
)
if not exist "%LORA%" (
  echo [ERROR] 找不到 LoRA 文件: %LORA%
  echo 可到 Hugging Face 下载 qwen4_mai_lora_qkv_gate.gguf 放到 models 目录。
  pause
  exit /b 1
)

curl -s --max-time 2 http://127.0.0.1:%PORT%/health >nul 2>&1
if not errorlevel 1 (
  echo llama-server already running on port %PORT%, opening chat page...
  call "%~dp0open_mai_chat.bat"
  exit /b 0
)

echo Starting Qwen4-35B-A3B UD-Q4_K_XL + Mai LoRA ...
echo First load may take 20-60 seconds. Keep the server window open.
start "mai-qwen4-q4" "%LLAMA_BIN%" -m "%BASE%" --lora "%LORA%" -c 4096 -np 1 --port %PORT% --host 127.0.0.1
timeout /t 5 /nobreak >nul
call "%~dp0open_mai_chat.bat"
