# 训练与导出记录（Qwen4-35B-A3B · 樱岛麻衣 LoRA）

这一版是在 RTX PRO 6000 96GB 上训的，1 epoch 约 40–60 分钟，云端租用成本约 10 元。
下面是可以照着复现的完整流程和踩过的坑。

## 1. 数据

| 项 | 数值 |
|---|---|
| 原始 json | 414 段 / 4749 条消息（1 条没有 user 的纯主动样本被丢弃） |
| 产出 | 413 条 `messages.jsonl` / 4687 条消息（user 2022、assistant 2252、system 413） |
| 字数 | 对话正文约 8.2 万字；加上每条 958 字的 system 共约 47.8 万字 |
| 麻衣先开口 | 230 段（保留：既教模型主动发消息，也被大量后续轮次复用） |
| 多气泡 | assistant 同一条里的多句用换行分隔（578 条），网页按行拆成多个气泡；相邻同角色消息在转换时合并（60 处） |
| system | 958 字人设提示词，每条样本首条都带（见 `config/system_prompt.txt`） |

长度分布（Qwen4 官方 tokenizer，含每条 system 643 token）：

| 上限 | 保留 |
|---|---|
| 1024 | 360 / 413（87%） |
| 1536 | 407 / 413（99%） |
| 2048 | 411 / 413（100%） |
| **2560** | **413 / 413（100%）** |

p50 776 / p90 1101 / max 2340，训练用 `MAI_LEN=2560`。

数据格式（`data/sample_conversations.json` 是可直接跑的示例）：

```json
[
  {"messages": [
    {"role": "user", "content": "在干嘛"},
    {"role": "assistant", "content": "刚收工\n怎么了，想我了？"}
  ]}
]
```

原始数据如果是 ShareGPT 的 `conversations` / `from` / `value` 格式也能直接喂给 `scripts/build_dataset.py`。

```bash
python scripts/build_dataset.py --src /path/to/train.json --out data/mai_messages.jsonl
```

转换规则：保留 system；相邻同角色合并；丢掉空内容；至少 1 条 user + 1 条 assistant；允许 assistant 先开口。

## 2. 训练环境

实测可用组合（不要随意降级，降级会触发依赖回溯地狱）：

```
torch 2.16.0+cu132 / transformers 5.27.1 / trl 1.20.0 / peft 0.22.0
torchao 0.18.0 / datasets 4.8.5 / bitsandbytes 0.51.0 / gguf 0.19.0
unsloth 2026.12.16
GPU：RTX PRO 6000 96GB
```

基座不用先合并成 bf16（57B bf16 太大），直接用官方 Q8_0 GGUF 分片 + config/tokenizer：

```
/root/autodl-tmp/mai_qwen4_base/
├── Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf   # 软链
├── config.json                                   # Qwen4 官方
└── tokenizer*（tokenizer-compat 版本）
```

CPU 上先验证：`AutoConfig → Qwen4MoeConfig`、`AutoTokenizer → 词表 248077`、模板渲染正常。
注意：`gguf_packed=True` 时必须显式传 `gguf_file=`，否则报 `ValueError`。

## 3. 训练

```bash
export MAI_PRECISION=gguf MAI_QUANT=Q8_0
export MAI_BASE_GGUF_DIR=/root/autodl-tmp/mai_qwen4_base
export MAI_DATA=data/mai_messages.jsonl MAI_LEN=2560
MAI_MAX_STEPS=10 python scripts/train_lora.py      # 先跑 10 步看单步秒数、显存、loss
```

确认没问题后全量：

```bash
MAI_EPOCHS=1 python scripts/train_lora.py > train.log 2>&1 &
```

配置要点（都在 `scripts/train_lora.py` 里）：

- LoRA `r=16, alpha=16, dropout=0`，`target_modules`: `q_proj k_proj v_proj o_proj in_proj_qkv in_proj_z out_proj`
- MoE 专家层用 `target_parameters=["gate_up_proj", "down_proj"]`（Unsloth fused expert LoRA，3D 张量）
- `per_device_train_batch_size=1, gradient_accumulation_steps=4, lr=2e-4 cosine, warmup_ratio=0.05`
- `assistant_only_loss=True`，`packing=False`，`bf16=True`
- 数据集直接交给 `SFTTrainer`（不要在数据集阶段预编码 `input_ids`，否则 v1 会报 `assistant_only_loss=True, but the dataset is not conversational`）

实测结果：

- 可训参数 937,000,960（2.46%）
- 413 条 / batch 4 = 104 步，loss 4.58 → 3.1–3.5
- 最终用的是 `checkpoint-100`：第 104 步保存时云端磁盘满（ENOSPC），最后 4 步没进 adapter，loss 已收敛，影响很小

## 4. 导出 LoRA GGUF

在 llama.cpp 仓库根目录下：

```bash
# 1) 给转换脚本打补丁，支持 3D 专家 LoRA
python scripts/patch_convert.py \
    --src convert_lora_to_gguf.py --dst convert_lora_qwen4.py

# 2) PEFT adapter -> GGUF（500 张量 / 250 组 lora_a+lora_b，约 2.37GiB）
python convert_lora_qwen4.py /path/to/qwen4_mai_lora \
    --outfile qwen4_mai_lora.gguf --outtype f16

# 3) 修复张量名：attn_qkv + attn_gate -> attn_qkv_gate（440 张量 / 2.56GB）
python scripts/fix_lora_qkv_gate.py \
    --src qwen4_mai_lora.gguf --dst qwen4_mai_lora_qkv_gate.gguf
```

**为什么要有第 3 步**：llama.cpp 的 `qwen4exp` 把线性注意力层的 QKV 和 gate 合并成了
`attn_qkv_gate.weight`（行序 `Q 2048 | K 2048 | V 4096 | z 4096`），而 PEFT 训出来的 LoRA 还是
`attn_qkv` / `attn_gate` 两个名字，直接挂会报：

```
LoRA tensor 'blk.0.attn_gate.weight' does not exist in base model
```

`fix_lora_qkv_gate.py` 把 30 个线性注意力层的两对 LoRA 融合成一对：

- `lora_a (2048, 32)`：每行 `[A_qkv(16) | A_gate(16)]`
- `lora_b (32, 12288)`：前 8192 行 `[B_qkv(16) | 0]`，后 4096 行 `[0 | B_gate(16)]`
- 融合后 rank 16→32、alpha 仍 16 → llama.cpp 的 scale 变成 0.5，所以 B 数值 ×2 补偿，与原训练等价

其余张量（含 3D 专家 LoRA `ffn_gate_exps / ffn_up_exps / ffn_down_exps`）原样拷贝。

## 5. 踩坑清单

1. **Qwen4 默认带思考**：模板会自动注入 `Reasoning effort is set to high.` 并在 assistant 前加空 ` thinking</think>`。训练数据没有思考内容，推理时要关掉（调用参数 `reasoning_effort="off"`，或旧版 Ollama 的 `PARAMETER reasoning_effort off`）。
2. **不要 bf16 合并 57B 再量化**：用「Q8 基座 + LoRA adapter」两件套，显存/内存都省。
3. **Ollama 0.40+ 已移除 LoRA**：`LoRA adapters are no longer supported`，不要再走 `ollama create`，改用 `llama-server --lora`。
4. **专家 LoRA 占体积 98.4%**：裁掉专家 LoRA 只留注意力层会快很多，但会复读、称呼错乱，不建议。
5. **云端账号出网限速**：实测 2–4MB/s，多开连接没用；分段下载 + 断点续传是必须的。
6. **磁盘**：56GB 基座 + 3.5GB adapter + 2.5GB GGUF 导出文件，云端数据盘要留够。
