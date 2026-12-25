@echo off
chcp 65001 >nul
title Mai Qwen4 Q8

rem ============================================================
rem  Edit the paths below, or copy local_config.example.bat to
rem  local_config.bat and override the variables there
rem  (local_config.bat is gitignored).
rem ============================================================
set "LLAMA_BIN=%USERPROFILE%\llama.cpp\llama-server.exe"
set "BASE=%~dp0..\models\Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
set "LORA=%~dp0..\models\qwen4_mai_lora_qkv_gate.gguf"
set "PORT=8089"
if exist "%~dp0local_config.bat" call "%~dp0local_config.bat"
if defined BASE_Q8 set "BASE=%BASE_Q8%"

if not exist "%LLAMA_BIN%" (
  echo [ERROR] llama-server.exe not found: %LLAMA_BIN%
  echo Edit LLAMA_BIN / BASE / LORA at the top of %~nx0
  pause
  exit /b 1
)
if not exist "%BASE%" (
  echo [ERROR] base GGUF shard 1 not found: %BASE%
  echo Edit BASE at the top of %~nx0
  pause
  exit /b 1
)
if not exist "%LORA%" (
  echo [ERROR] LoRA file not found: %LORA%
  echo Download qwen4_mai_lora_qkv_gate.gguf from Hugging Face into the models folder.
  pause
  exit /b 1
)

curl -s --max-time 2 http://127.0.0.1:%PORT%/health >nul 2>&1
if not errorlevel 1 (
  echo llama-server already running on port %PORT%, opening chat page...
  call "%~dp0open_mai_chat.bat"
  exit /b 0
)

echo Starting Qwen4-35B-A3B Q8 + Mai LoRA ...
echo First load may take 20-60 seconds. Keep the server window open.
start "mai-qwen4-q8" "%LLAMA_BIN%" -m "%BASE%" --lora "%LORA%" -c 4096 -np 1 --port %PORT% --host 127.0.0.1
timeout /t 6 /nobreak >nul
call "%~dp0open_mai_chat.bat"
