@echo off
rem Copy this file to local_config.bat (same folder) and edit paths for your machine.
rem local_config.bat is gitignored. Keep only the variables you need to override.

set "LLAMA_BIN=%USERPROFILE%\llama.cpp\llama-server.exe"
set "BASE_Q8=%~dp0..\models\Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
set "BASE_Q4=%~dp0..\models\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
set "LORA=%~dp0..\models\qwen4_mai_lora_qkv_gate.gguf"
set "PORT=8089"
