---
license: other
license_name: other
base_model: Qwen/Qwen4-35B-A3B
tags:
  - lora
  - gguf
  - llama.cpp
  - qwen4
  - character-ai
  - chatbot
language:
  - zh
---

# mai-sakurajima-35b-qwen4-35b-a3b / Qwen4-35B-A3B · 樱岛麻衣 LoRA

基于 **Qwen4-35B-A3B** 的 LoRA 微调（unsloth + trl SFT，`r=16 / alpha=16`，1 epoch / 104 步），
语气与分句风格学自《青春猪头少年系列》樱岛麻衣的微信式多轮对话，回复每换行一条、拆成多个气泡发给对方。

代码、训练/导出脚本、仿微信聊天前端在 GitHub：
**https://github.com/qiaoyichen7/mai-sakurajima-35b-qwen4-35b-a3b**

## 文件

| 文件 | 大小 | 说明 |
|---|---|---|
| `qwen4_mai_lora_qkv_gate.gguf` | 2.56GB | llama.cpp `--lora` 用的融合版：已把线性注意力层的 `attn_qkv` + `attn_gate` 融成基座期望的 `attn_qkv_gate`（rank 32 / alpha 16，数值与原训练等价） |

发布策略：**不公开完整训练集，也不上传原始 PEFT adapter，只发布融合后的权重**。

说明：原始 PEFT adapter（`adapter_model.safetensors`，3.49GB，含注意力层 + MoE 专家层 3D LoRA）没有上传，
因为 llama.cpp 不能直接挂它；需要的话可以用 GitHub 仓库里的 `scripts/train_lora.py` 复现训练得到，
或按 `docs/TRAINING.md` 的导出流程从自己的 adapter 生成同款 GGUF。

## 怎么用

1. 基座：自己下载 `unsloth/Qwen4-35B-A3B-GGUF`，推荐 `Q8_0`（两分片 55.9GB）或 `UD-Q4_K_XL`（约 34GB）
2. 推理：用带 `qwen4exp` 支持的 llama.cpp（b13708 Vulkan 版实测可用），直接挂 LoRA：

```bash
llama-server -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --lora qwen4_mai_lora_qkv_gate.gguf \
  -c 4096 -np 1 --port 8089 --host 127.0.0.1
```

3. 前端：把 `qwen4_mai_lora_qkv_gate.gguf` 放进 GitHub 仓库的 `models/` 目录，双击 `scripts/start_mai_Q8.bat`（或 `start_mai_Q4.bat`）即可打开仿微信聊天页

注意：

- **Ollama 0.40+ 已移除 LoRA 支持**，不要用 `ollama create`，请用 `llama-server --lora`
- 如果挂的是未经融合的原始 LoRA GGUF，会报 `LoRA tensor 'blk.0.attn_gate.weight' does not exist in base model`，换用本仓库的 `qkv_gate` 版本即可
- Qwen4 默认开思考，推理时请关掉（`reasoning_effort="off"` 或对应参数），训练数据里没有思考内容

## 实测速度（32GB 内存 + RTX 3060 Ti 8GB，Vulkan）

| 配置 | 生成速度 |
|---|---|
| Q8_0 + 完整 LoRA | 3.6–4.5 tok/s |
| UD-Q4_K_XL + 完整 LoRA | 4.5–6.0 tok/s |
| UD-Q4_K_XL 无 LoRA（基线） | 17.5–20.8 tok/s |

MoE 专家 LoRA 占 LoRA 体积 98.4%，是挂 LoRA 后掉速的主要原因；裁掉专家 LoRA 会复读、叫错名字，不推荐。

## 免责声明

训练数据整理自《青春猪头少年系列》中樱岛麻衣的台词与场景，版权属于原作者与出版方。
本权重属于同人衍生作品，仅供学习与个人交流使用，**请勿商用**；如原权利方有异议请联系删除。
