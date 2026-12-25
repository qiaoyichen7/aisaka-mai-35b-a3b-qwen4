# aisaka-mai-35b-a3b/Qwen4-35B-A3B · 樱岛麻衣中文本地部署大模型人机恋微信对话版

> 基于 **Qwen4-35B-A3B** 的 LoRA 微调项目
> 附带一个仿微信的多气泡网页聊天前端，支持流式输出、图片输入、本地语音转写、长期记忆

![聊天界面](docs/screenshot.png)

上一版（Qwen3-14B，14.6GB Q8、低配机器更友好）：https://github.com/qiaoyichen7/aisaka-mai-14b-qwen3-14b

## 这一版有什么

- **基座**：Qwen4-35B-A3B（MoE，激活约 3B）官方 Q8_0 GGUF，两分片 55.9GB；LoRA **不合并权重**，llama.cpp `--lora` 直接挂载，省内存也省事
- **数据**：413 段微信式多轮对话（4687 条消息：user 2022 / assistant 2252；对话正文约 8.2 万字，加上每条 958 字的人设 system 共约 47.8 万字；230 段是麻衣先开口）；麻衣多句连发用换行分隔
- **训练**：unsloth + trl SFT，LoRA `r=16 / alpha=16`，注意力层 + MoE 专家层（3D LoRA），1 epoch / 104 步，loss 4.58 → 3.1–3.5
- **踩坑修复**（都在仓库里）：
  - 给 llama.cpp 的 `convert_lora_to_gguf.py` 打补丁，让 3D 专家 LoRA 能转 GGUF
  - `qwen4exp` 基座把线性注意力的 QKV + gate 合并成了 `attn_qkv_gate`，提供融合脚本，把 PEFT 的两对 LoRA 融成一对、数值等价
- **前端**：单文件 `web/mai_wechat.html`，仿微信电脑版
  - 多气泡：麻衣每换行落成一个新气泡，等待首字时显示「正在输入」三点动画
  - 流式输出、Enter 发送 / Shift+Enter 换行、聊天记录存浏览器
  - **语音输入**：仿微信按住说话（按住按钮 / 空格 / Alt，上滑取消，松开自动发送），启动脚本自动允许麦克风
  - **长期记忆**：说「你要记住…」时模型输出 `@@MEMO@@` 标记，页面隐藏该行并存入长期记忆，左侧栏可管理，每次请求自动拼进 system
  - **图片输入**：按钮 / 粘贴 / 拖拽，自动压缩、缩略图、看大图；纯文本基座会如实告知看不到图，带视觉投影的模型自动切多模态格式

## 下载即用

训练好的 LoRA 权重（`qwen4_mai_lora_qkv_gate.gguf`，2.56GB）在 Hugging Face：
**https://huggingface.co/qiaoyichen7/aisaka-mai-35b-a3b-qwen4**

还需要准备两样（都比较大，不在本仓库里）：

1. **llama.cpp**：用带 `qwen4exp` 支持的版本，Windows 直接下官方 Release 解压即可（实测 b13708 Vulkan 版）
2. **基座 GGUF**：`unsloth/Qwen4-35B-A3B-GGUF`，要速度和省内存下 `UD-Q4_K_XL`（约 34GB），要精度下 `Q8_0`（两分片 55.9GB）

然后把三样东西摆好、双击启动：

```powershell
git clone https://github.com/qiaoyichen7/aisaka-mai-35b-a3b-qwen4
cd aisaka-mai-35b-a3b-qwen4
mkdir models
# 把 Qwen4 基座两分片和 qwen4_mai_lora_qkv_gate.gguf 放进 models\
# 复制 scripts\local_config.example.bat 为 scripts\local_config.bat，改里面的 LLAMA_BIN 等路径
scripts\start_mai_Q8.bat
```

bat 会启动 `llama-server`（8089 端口）并用独立配置目录的 Edge 打开聊天页，第一次加载 20–60 秒。
Q8 在 32GB 内存上能跑但偏慢，想快就换 `scripts\start_mai_Q4.bat`。

## 目录结构

```
aisaka-mai-35b-a3b-qwen4/
├── README.md
├── LICENSE
├── .gitignore
├── config/
│   ├── system_prompt.txt        # 训练时每条数据用的 958 字人设 SYSTEM
│   └── Modelfile.template       # 旧版 Ollama 用的 Modelfile 模板（留作参考，见文档说明）
├── scripts/
│   ├── build_dataset.py         # 原始对话 JSON -> messages.jsonl（合并相邻同角色、保留 system）
│   ├── train_lora.py            # unsloth + trl SFT 训练脚本（Qwen4-35B-A3B，可挂 Q8 GGUF 基座）
│   ├── patch_convert.py         # 给 llama.cpp convert_lora_to_gguf.py 打 3D 专家 LoRA 补丁
│   ├── fix_lora_qkv_gate.py     # 融合 attn_qkv + attn_gate LoRA -> attn_qkv_gate
│   ├── start_mai_Q8.bat         # 一键启动 Q8 基座 + LoRA + 聊天页
│   ├── start_mai_Q4.bat         # 一键启动 UD-Q4_K_XL 基座 + LoRA（更快）
│   ├── open_mai_chat.bat        # 只打开聊天页（独立 Edge 配置目录，自动允许麦克风）
│   └── local_config.example.bat # 本机路径覆盖示例，复制成 local_config.bat 使用（已 gitignore）
├── web/
│   ├── mai_wechat.html          # 仿微信单文件前端（无构建、无后端）
│   ├── avatar_sakurajima.jpg    # 对方头像
│   └── avatar_cheng.jpg         # 自己头像
├── data/
│   └── sample_conversations.json # 3 段示例对话，展示数据格式
└── docs/
    ├── TRAINING.md              # 训练、导出、踩坑的完整记录
    ├── DEPLOY.md                # 本地部署、实测速度、前端功能、故障排查
    ├── HF_MODEL_CARD.md         # Hugging Face 模型主页那份说明
    └── screenshot.png           # 界面截图
```

## 本地运行

详细步骤、实测速度和故障排查见 [docs/DEPLOY.md](docs/DEPLOY.md)，这里只列要点：

- 启动命令：`llama-server -m <Q8 第一分片>.gguf --lora qwen4_mai_lora_qkv_gate.gguf -c 4096 -np 1 --port 8089 --host 127.0.0.1`
- 32GB 内存 + RTX 3060 Ti 8GB 实测：Q8 + LoRA 首轮 prefill 约 10 tok/s、生成 3.6–4.5 tok/s；Q4_K_XL + LoRA 生成 4.5–6 tok/s；不带 LoRA 的 Q4 基线约 18–20 tok/s
- 慢的根源是 MoE 专家 LoRA（占 LoRA 体积 98.4%），挂它比基座慢约 4 倍；裁掉专家 LoRA 会复读、叫错名字，不建议
- **Ollama 0.40+ 已不支持 LoRA**（`LoRA adapters are no longer supported`），所以用 `llama-server --lora`；`config/Modelfile.template` 只给仍支持 `ADAPTER` 的旧版 Ollama 参考
- 语音输入用浏览器 Web Speech API（Edge 走微软在线识别，需要联网）；必须用 `open_mai_chat.bat` 打开的 Edge 才会自动允许麦克风

## 训练与导出

完整记录见 [docs/TRAINING.md](docs/TRAINING.md)，流程概览：

```bash
# 1. 数据（示例只有 3 段，真实数据不随仓库分发）
python scripts/build_dataset.py --src /path/to/train.json --out data/mai_messages.jsonl

# 2. 训练（Q8 GGUF 基座目录里放 分片软链 + 官方 config/tokenizer）
export MAI_BASE_GGUF_DIR=/root/autodl-tmp/mai_qwen4_base
export MAI_DATA=data/mai_messages.jsonl MAI_LEN=2560 MAI_EPOCHS=1
python scripts/train_lora.py

# 3. 导出 LoRA GGUF（在 llama.cpp 目录下）
python scripts/patch_convert.py --src convert_lora_to_gguf.py --dst convert_lora_qwen4.py
python convert_lora_qwen4.py /path/to/adapter --outfile qwen4_mai_lora.gguf --outtype f16
python scripts/fix_lora_qkv_gate.py --src qwen4_mai_lora.gguf --dst qwen4_mai_lora_qkv_gate.gguf
```

训练环境：torch 2.16.0+cu132 / transformers 5.27.1 / trl 1.20.0 / peft 0.22.0 / unsloth 2026.12.16，RTX PRO 6000 96GB，1 epoch 约 40–60 分钟。

注意事项：

- Qwen4 默认带思考（模板会注入 `Reasoning effort is set to high.`），训练数据没有思考内容，推理时要关掉（`reasoning_effort="off"` 或对应参数）
- 不要 bf16 合并 57B 再量化，用「Q8 基座 + LoRA adapter」两件套
- 基座里 `gguf_packed=True` 必须显式传 `gguf_file=`，否则 `ValueError`
- 数据集直接交给 `SFTTrainer`，不要预编码 `input_ids`，否则 `assistant_only_loss=True` 会报「dataset is not conversational」

## 数据与权重说明

本仓库**只包含代码、配置、界面和少量示例对话**，不包含完整训练集

- 完整数据集整理自《青春猪头少年系列》中樱岛麻衣的台词与场景，版权属于原作者与出版方，不适合公开分发
- 训练出的 LoRA 是衍生作品，请自行评估使用范围，**不要商用**
- 头像由项目作者提供，仅作界面演示
- 基座 Qwen4-35B-A3B 遵循其原始开源协议

如果你想复现，可以自己整理同类多轮对话数据，格式见 `data/sample_conversations.json`。

---

## License

代码部分 MIT，见 [LICENSE](LICENSE)。模型权重与角色设定相关内容的权利归原权利方所有。
