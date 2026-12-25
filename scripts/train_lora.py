#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen4-35B-A3B LoRA 训练脚本（unsloth + trl SFT，assistant_only_loss）

数据：build_dataset.py 产出的 messages.jsonl（每行 {"messages": [...]}）
基座：默认直接读官方 Q8_0 GGUF 分片 + 官方 config/tokenizer（不需要先合并权重）

环境变量：
  MAI_PRECISION     gguf（默认）| bnb4 | bf16
  MAI_QUANT         gguf 模式下的量化目录名，默认 Q8_0
  MAI_BASE_GGUF_DIR gguf 模式下的基座目录，默认 /root/autodl-tmp/mai_qwen4_base
                    目录里要有：
                      Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf（分片软链即可）
                      config.json / tokenizer*.json / tokenizer_config.json
  MAI_MODEL_DIR     bf16 模式下的基座目录，默认 Qwen/Qwen4-35B-A3B
  MAI_DATA          训练数据，默认 data/mai_messages.jsonl
  MAI_OUT           adapter 输出目录，默认 output/qwen4_mai_lora
  MAI_LEN           最大序列长度，默认 2560
  MAI_EPOCHS        epoch 数，默认 1
  MAI_MAX_STEPS     最大步数，默认 0（按 epoch 跑完）；调试时设 10 看速度
  MAI_RANK / MAI_ALPHA   LoRA rank / alpha，默认 16 / 16
  MAI_EXPERTS       1=也给 MoE 专家层挂 LoRA（target_parameters），默认 1
  MAI_ASSISTANT_ONLY 1=只在 assistant 回复上算 loss，默认 1

示例：
  export MAI_BASE_GGUF_DIR=/root/autodl-tmp/mai_qwen4_base
  export MAI_DATA=data/mai_messages.jsonl MAI_LEN=2560 MAI_EPOCHS=1
  python scripts/train_lora.py
"""
import os

import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

PREC = os.environ.get("MAI_PRECISION", "gguf").lower()
DATA = os.environ.get("MAI_DATA", "data/mai_messages.jsonl")
OUT = os.environ.get("MAI_OUT", "output/qwen4_mai_lora")
MAX_STEPS = int(os.environ.get("MAI_MAX_STEPS", "0"))
EPOCHS = float(os.environ.get("MAI_EPOCHS", "1"))
RANK = int(os.environ.get("MAI_RANK", "16"))
ALPHA = int(os.environ.get("MAI_ALPHA", "16"))
MAX_LEN = int(os.environ.get("MAI_LEN", "2560"))
EXPERTS = os.environ.get("MAI_EXPERTS", "1") == "1"
ASST_ONLY = os.environ.get("MAI_ASSISTANT_ONLY", "1") == "1"

if PREC == "gguf":
    quant = os.environ.get("MAI_QUANT", "Q8_0")
    base_dir = os.environ.get("MAI_BASE_GGUF_DIR", "/root/autodl-tmp/mai_qwen4_base")
    load_kwargs = dict(
        model_name=base_dir,
        gguf_file=f"{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf",
        gguf_packed=True,
        offload_layers="auto",
        load_in_4bit=False,
    )
elif PREC == "bnb4":
    load_kwargs = dict(model_name="danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit",
                       load_in_4bit=True)
else:
    load_kwargs = dict(model_name=os.environ.get("MAI_MODEL_DIR", "Qwen/Qwen4-35B-A3B"),
                       dtype=torch.bfloat16, load_in_4bit=False, full_finetuning=False)

print(f"[config] precision={PREC} rank={RANK} alpha={ALPHA} len={MAX_LEN} "
      f"experts={EXPERTS} assistant_only={ASST_ONLY}", flush=True)

model, tokenizer = FastLanguageModel.from_pretrained(max_seq_length=MAX_LEN, **load_kwargs)

ds = load_dataset("json", data_files=DATA, split="train")
print(f"[data] 原始 {len(ds)} 条；列 = {ds.column_names}", flush=True)


def keep(row):
    out = tokenizer.apply_chat_template(row["messages"], tokenize=True,
                                        add_generation_prompt=False, return_dict=True)
    ids = out["input_ids"]
    return 0 < len(ids) <= MAX_LEN


before = len(ds)
ds = ds.filter(keep)
print(f"[data] 过滤后 {len(ds)}/{before} 条在 {MAX_LEN} token 内", flush=True)
if not len(ds):
    raise SystemExit("没有样本落在长度上限内")

peft_kwargs = dict(
    r=RANK,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "in_proj_qkv", "in_proj_z", "out_proj"],
    lora_alpha=ALPHA,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
if EXPERTS:
    # MoE 专家层（3D 参数）需要 Unsloth 的 fused expert LoRA，配合 patch_convert.py 才能导出 GGUF
    peft_kwargs["target_parameters"] = ["gate_up_proj", "down_proj"]

model = FastLanguageModel.get_peft_model(model, **peft_kwargs)
model.print_trainable_parameters()

args_kw = dict(
    max_length=MAX_LEN,
    packing=False,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=EPOCHS,
    learning_rate=2e-4,
    optim="adamw_8bit",
    weight_decay=0.001,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    logging_steps=1,
    save_steps=50,
    save_total_limit=2,
    output_dir=OUT,
    seed=3407,
    report_to="none",
    bf16=True,
)
if ASST_ONLY:
    args_kw["assistant_only_loss"] = True
if MAX_STEPS > 0:
    args_kw["max_steps"] = MAX_STEPS
    args_kw["num_train_epochs"] = 1.0

try:
    args = SFTConfig(**args_kw)
except TypeError as e:
    print(f"[warn] SFTConfig 不接受某参数，去掉 assistant_only_loss 重试：{e}", flush=True)
    args_kw.pop("assistant_only_loss", None)
    args = SFTConfig(**args_kw)

trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=args)
trainer.train()

model.save_pretrained(OUT)
tokenizer.save_pretrained(OUT)
print(f"[done] adapter 已写到 {OUT}", flush=True)
