#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把原始对话数据转成 Unsloth / TRL 训练用的 messages.jsonl

输入支持两种常见格式（自动识别）：
  - ShareGPT:  [{"conversations": [{"from": "human", "value": "..."}, ...]}, ...]
  - OpenAI:    [{"messages": [{"role": "user", "content": "..."}, ...]}, ...]

规则：
  1. system 保留在首条，不丢弃（拿到 system 的人设提示词才能训进模型）
  2. 相邻同角色消息用换行合并（对应微信多气泡连发），避免模板里出现连续两条同 role
  3. 丢掉空内容；一条样本里至少要有 1 条 user 和 1 条 assistant
  4. 允许 assistant 先开口（教模型「主动发消息」）

用法：
  python build_dataset.py --src train.json --out data/mai_messages.jsonl
"""
import argparse
import json
from pathlib import Path

ROLE_MAP = {
    "human": "user", "gpt": "assistant", "system": "system",
    "user": "user", "assistant": "assistant",
}


def convert(rows):
    stats = {"kept": 0, "dropped": 0, "merged": 0, "sys_lens": []}
    out = []
    for rec in rows:
        conv = rec.get("conversations") or rec.get("messages") or []
        msgs = []
        for turn in conv:
            role = ROLE_MAP.get(turn.get("role") or turn.get("from") or "", "")
            content = (turn.get("content") or turn.get("value") or "").strip()
            if not role or not content:
                continue
            if msgs and msgs[-1]["role"] == role:
                msgs[-1]["content"] += "\n" + content
                stats["merged"] += 1
            else:
                msgs.append({"role": role, "content": content})

        body = [m for m in msgs if m["role"] != "system"]
        n_user = sum(1 for m in body if m["role"] == "user")
        n_asst = sum(1 for m in body if m["role"] == "assistant")
        if n_user < 1 or n_asst < 1:
            stats["dropped"] += 1
            continue
        if msgs and msgs[0]["role"] == "system":
            stats["sys_lens"].append(len(msgs[0]["content"]))
        out.append({"messages": msgs})
        stats["kept"] += 1
    return out, stats


def main():
    ap = argparse.ArgumentParser(description="原始对话 JSON -> messages.jsonl")
    ap.add_argument("--src", required=True, help="原始数据（ShareGPT 或 OpenAI messages 格式）")
    ap.add_argument("--out", default="data/mai_messages.jsonl", help="输出的 jsonl 路径")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = json.loads(src.read_text(encoding="utf-8"))
    samples, st = convert(rows)

    with out.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"wrote {st['kept']} / {len(rows)} "
          f"(dropped {st['dropped']}, merged {st['merged']} 处同角色相邻)")
    if st["sys_lens"]:
        print(f"system 平均 {sum(st['sys_lens']) / len(st['sys_lens']):.0f} 字，"
              f"最长 {max(st['sys_lens'])} 字")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
