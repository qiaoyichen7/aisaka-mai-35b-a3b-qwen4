# 本地部署与实测（Qwen4-35B-A3B + LoRA）

## 1. 需要的三样东西

| 东西 | 说明 | 从哪来 |
|---|---|---|
| `llama-server.exe` | llama.cpp 推理服务，需支持 `qwen4exp` 与 `--lora` | llama.cpp b13708 Windows Vulkan 版实测可用；官方 Release 解压即用 |
| 基座 GGUF | Q8_0 两分片 55.9GB，或 UD-Q4_K_XL 约 34GB | `unsloth/Qwen4-35B-A3B-GGUF`（HF / ModelScope） |
| 微调 LoRA | `qwen4_mai_lora_qkv_gate.gguf`（2.56GB） | 本项目 Hugging Face 仓库 |

目录建议：

```
mai-sakurajima-35b-qwen4-35b-a3b/
├── models/
│   ├── Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
│   ├── Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf   # llama-server 会自动找同目录的 00002
│   ├── Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
│   ├── Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
│   └── qwen4_mai_lora_qkv_gate.gguf
└── scripts/
    ├── start_mai_Q8.bat
    ├── start_mai_Q4.bat
    ├── open_mai_chat.bat
    └── local_config.bat          # 可选，你自己的路径覆盖
```

`models/` 已在 `.gitignore` 里，不会进 git。

## 2. 启动

1. 复制 `scripts/local_config.example.bat` 为 `scripts/local_config.bat`，把 `LLAMA_BIN`、`BASE_Q8`、`BASE_Q4`、`LORA` 改成自己的路径（不改也能直接编辑 bat 顶部）。
2. 双击 `scripts/start_mai_Q8.bat`：
   - 先检查 8089 端口，已在运行就直接开网页；
   - 否则新开一个黑框跑 `llama-server`，等 5–6 秒后自动用 Edge 打开聊天页。
   - 第一次加载模型约 20–60 秒，黑框别关。
3. Q8 太慢就关掉黑框，换 `scripts/start_mai_Q4.bat`（UD-Q4_K_XL 基座，体积小很多、更快）。
4. `scripts/open_mai_chat.bat` 单独用来重开聊天窗口：它用独立 Edge 配置目录 `%LOCALAPPDATA%\MaiWeChatEdge`，并带 `--use-fake-ui-for-media-stream`，**语音输入不再每次弹麦克风权限框**（聊天记录也在这个独立目录里）。

`llama-server` 实际命令：

```
llama-server.exe -m <Q8 第一分片>.gguf --lora qwen4_mai_lora_qkv_gate.gguf -c 4096 -np 1 --port 8089 --host 127.0.0.1
```

- `-c 4096`：system 约 640 token，日常聊天够用（想更长改 bat 即可）。
- `-np 1`：只开一个 slot，否则上下文会被分掉。

## 3. 实测速度

测试机：32GB DDR4（双通道 2667MHz）+ RTX 3060 Ti 8GB，Windows，llama.cpp b13708 Vulkan。

| 配置 | prefill | 生成 |
|---|---|---|
| Q8_0 + 完整 LoRA（主用） | ~10 tok/s | 3.6–4.5 tok/s |
| UD-Q4_K_XL + 完整 LoRA | 16 tok/s | 4.5–6.0 tok/s |
| UD-Q4_K_XL 不带 LoRA（基线） | 43 tok/s | 17.5–20.8 tok/s |
| UD-Q4_K_XL + 仅注意力 LoRA | 76 tok/s | 16–18.5 tok/s（会复读、叫错名字，不推荐） |

细节：

- Q8 + LoRA 加载约 20 秒；首轮 prefill 675 token 约 61–70 秒；之后命中前缀缓存（`cache_n≈659`），换轮 prefill 只要约 1 秒，短回复 1–2 秒出完。
- 16GB 内存时 Q8 大量走 SSD 分页，只有 0.5–4 tok/s；**建议至少 32GB 内存**，64GB 以上更稳。
- 慢的根源是 MoE 专家 LoRA（占 LoRA 体积 98.4%），llama.cpp 运行时挂它比基座慢约 4 倍；想又快又保真只能预先把 LoRA 烧进 Q8 权重（本项目未做）。
- 上下文/前缀缓存都在内存里，所以第一句话要等挺久，后面就快了。

## 4. 前端功能说明（web/mai_wechat.html）

单文件 HTML，无构建、无后端；只请求本地 `http://127.0.0.1:8089`。头像引用同目录的 `avatar_sakurajima.jpg`（对方）和 `avatar_cheng.jpg`（自己）。

### 仿微信界面

- 左侧导航栏 + 会话列表，右侧聊天区；自己绿色气泡靠右，对方白色气泡靠左，带尖角；间隔 >5 分钟才插入时间分隔。
- 麻衣的回复每换行落成一个新气泡（训练数据里多句就是用换行分隔的）；等待首字时显示「正在输入」三点动画。
- Enter 发送、Shift+Enter 换行；聊天记录存 `localStorage`（`mai_wechat_history_v1`），最多 200 条，超出存储预算时自动省略最旧的图片；右上「清空聊天记录」同时清上下文。

### 语音输入（仿微信「按住说话」）

- 点输入框右侧麦克风切到语音模式，输入框变成「按住 说话」按钮。
- **按住按钮 / 按住空格 / 按住 Alt** 开始说话；上滑超过 48px 取消；松开自动发送。
- 键盘模式（普通打字）下：空格照常打字，只有输入框为空或焦点不在输入框时，按空格才会触发说话。
- 角落黑色浮层显示声波、计时、实时转写文字和提示（「松开 结束」/「松手上滑 取消」）；上限 60 秒；说话不足 350ms 提示「说话时间太短」；空结果提示「没听清，再说一次」。
- 用的是浏览器 Web Speech API（Edge 走微软在线识别服务，**需要联网**）。语音是本地浏览器采集，不经过任何自建服务器。

### 长期记忆

- 提示词约定：当你明确说「你要记住…」「记一下…」「别忘了…」时，模型先正常回一句，再另起一行输出 `@@MEMO@@ 内容`。
- 页面在流式输出时隐藏 `@@MEMO@@` 行，完成后把内容存进 `localStorage`（`mai_wechat_memory_v1`），并弹出「已记住」提示；模型偶尔忘记打标记时，页面用规则从你的原话兜底提取。
- 每次发请求都会把记忆列表拼到 system 提示词末尾；清空聊天记录不会清记忆。
- 左侧栏底部「长期记忆」可查看、添加、删除、清空，最多 80 条，自动去重。

### 图片输入

- 工具栏图片按钮、`Ctrl+V` 粘贴截图、直接把图片拖进聊天区，最多 9 张、单张 ≤20MB；自动压到最长边 1280 的 JPEG（小 GIF 保留动图）。
- 选好后输入框上方出现缩略图（× 移除），可配文字一起发；发出后显示在右侧，点开看大图（Esc 或点遮罩关闭）。
- **当前基座 Qwen4-35B-A3B 是纯文本模型、没有 mmproj，看不到图片内容**：页面会提示，并把消息降级成「一程发来一张图片，但你现在看不到图片内容…+ 附言」，模型侧会如实说看不到。
- 页面会探测 `llama-server /props` 的 `modalities.vision`；以后换带视觉投影（mmproj）的模型时会自动改用多模态 `image_url` 格式发送（只带最近 2 条带图消息），不用改代码。

## 5. 改人设 / 名字 / 头像

- **改名字**：`web/mai_wechat.html` 里的 `SYSTEM`（搜索 `const SYSTEM`），把人设、对方称呼改掉即可；同时页面左上角会话名、标题等文字也在 HTML 里，直接搜「桜島」「一程」。
- **改头像**：替换 `web/avatar_sakurajima.jpg`（对方）和 `web/avatar_cheng.jpg`（自己）。
- **改 system 提示词**：网页版把训练时的 958 字人设（`config/system_prompt.txt`）里的名字换成了「桜島 / 一程」，并在末尾追加了长期记忆说明；正式使用时不要大改这个人设，否则和训练分布不一致，语气会漂。
- **换端口**：同时改 bat 里的 `PORT` 和 `mai_wechat.html` 顶部的 `API`。

## 6. 故障排查

| 现象 | 原因 / 处理 |
|---|---|
| 页面一直显示「未连接」 | 黑框里没看到 `listening on http://127.0.0.1:8089`；检查端口占用、模型是否加载失败；页面会显示具体提示，启动后按 F5 刷新 |
| 报 `unable to allocate Vulkan0 buffer` / OOM | 显存不够：换 Q4 bat，或在 bat 命令末尾加 `-ngl 4` 限制卸载到 GPU 的层数 |
| 回复很慢 / 卡 | 首轮 prefill 60 秒左右是正常的（32GB 内存）；先确认没有别的程序占内存；长期使用建议 Q4 或更大内存 |
| 挂 LoRA 报 `LoRA tensor 'blk.0.attn_gate.weight' does not exist` | 用的是没融合的 `qwen4_mai_lora.gguf`，换成 `qwen4_mai_lora_qkv_gate.gguf` |
| 出现奇怪的思考文字 / 慢在思考 | Qwen4 默认开思考；推理时关掉（`reasoning_effort="off"` 等） |
| 语音没反应 | 微软在线识别需要联网；确认用的是 `open_mai_chat.bat` 打开的 Edge（自动授权麦克风）；WorkBuddy 等内置预览面板没有麦克风 |
| 换电脑后聊天记录是空的 | 历史与记忆都在浏览器 `localStorage` 的独立配置目录里，换目录/换浏览器不会带过去 |
