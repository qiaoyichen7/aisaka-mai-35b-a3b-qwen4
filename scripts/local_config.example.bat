@echo off
rem 复制本文件为 local_config.bat（同目录），改成你自己的路径即可，不会提交到 git
rem 按需保留/修改，不需要的变量可以删掉

set "LLAMA_BIN=%USERPROFILE%\llama.cpp\llama-server.exe"
set "BASE_Q8=%~dp0..\models\Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
set "BASE_Q4=%~dp0..\models\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
set "LORA=%~dp0..\models\qwen4_mai_lora_qkv_gate.gguf"
set "PORT=8089"
