# mai-sakurajima-35b-qwen4-35b-a3b/Qwen4-35B-A3B · 樱岛麻衣中文本地部署大模型人机恋微信对话版

基于 **Qwen4-35B-A3B** 的 LoRA 微调项目，附带一个仿微信的多气泡网页聊天前端，支持流式输出、图片输入、本地语音转写、长期记忆。

![聊天界面](docs/screenshot.png)

## 下载即用

训练好的 LoRA 权重（`qwen4_mai_lora_qkv_gate.gguf`，2.56GB）在 Hugging Face：
**https://huggingface.co/qiaoyichen7/mai-sakurajima-35b-qwen4-35b-a3b**

还需要准备两样（都比较大，不在本仓库里）：

1. **llama.cpp**：用带 `qwen4exp` 支持的版本，Windows 直接下官方 Release 解压即可（实测 b13708 Vulkan 版）
2. **基座 GGUF**：`unsloth/Qwen4-35B-A3B-GGUF`，要速度和省内存下 `UD-Q4_K_XL`（约 34GB），要精度下 `Q8_0`（两分片 55.9GB）

然后把三样东西摆好、双击启动：

```powershell
git clone https://github.com/qiaoyichen7/mai-sakurajima-35b-qwen4-35b-a3b
cd mai-sakurajima-35b-qwen4-35b-a3b
mkdir models
# 把 Qwen4 基座两分片和 qwen4_mai_lora_qkv_gate.gguf 放进 models\
# 复制 scripts\local_config.example.bat 为 scripts\local_config.bat，改里面的 LLAMA_BIN 等路径
scripts\start_mai_Q8.bat
```

bat 会启动 `llama-server`（8089 端口）并用独立配置目录的 Edge 打开聊天页，第一次加载 20–60 秒。
Q8 在 32GB 内存上能跑但偏慢，想快就换 `scripts\start_mai_Q4.bat`。
