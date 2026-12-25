#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给 llama.cpp 的 convert_lora_to_gguf.py 打补丁，使其支持 Qwen4 的 3D 专家 LoRA

PEFT 的 ParamWrapper(target_parameters=["gate_up_proj", "down_proj"]) 训出来的
MoE 专家 LoRA 是 3D 张量（每个专家一份 A/B），官方转换脚本不认。
本脚本在转换脚本里插入 _lora_experts_3d()，把专家 LoRA 拆成
ffn_gate_exps / ffn_up_exps / ffn_down_exps 的 lora_a / lora_b。

用法（在 llama.cpp 仓库根目录下）：
  python scripts/patch_convert.py \
      --src convert_lora_to_gguf.py --dst convert_lora_to_gguf_qwen4.py
"""
import argparse
import io

HELPER = '''

def _lora_experts_3d(data_torch, name, bid):
    """PEFT ParamWrapper(target_parameters) 的 3D 专家 LoRA -> GGUF lora_a/lora_b"""
    A, B = data_torch.get_lora_A_B()
    r = 16
    assert A.shape[0] % r == 0
    n_exp = A.shape[0] // r
    in_dim = A.shape[-1]
    A3 = A.reshape(n_exp, r, in_dim).contiguous()          # (e, r, in)
    out_dim = B.shape[0]
    B3 = B.reshape(out_dim, r, n_exp).permute(2, 0, 1).contiguous()  # (e, out, r)

    def nm(mt):
        return gguf.TENSOR_NAMES[mt].format(bid=bid) + ".weight"

    logger.info("expert lora %s: e=%d r=%d in=%d out=%d", name, n_exp, r, in_dim, out_dim)
    if out_dim == 1024:      # gate_up: 2 * moe_intermediate_size
        n_ff = out_dim // 2
        yield (nm(gguf.MODEL_TENSOR.FFN_GATE_EXP) + ".lora_a", A3)
        yield (nm(gguf.MODEL_TENSOR.FFN_GATE_EXP) + ".lora_b", B3[:, :n_ff, :].contiguous())
        yield (nm(gguf.MODEL_TENSOR.FFN_UP_EXP) + ".lora_a", A3)
        yield (nm(gguf.MODEL_TENSOR.FFN_UP_EXP) + ".lora_b", B3[:, n_ff:, :].contiguous())
    elif out_dim == 2048:    # down: hidden_size
        yield (nm(gguf.MODEL_TENSOR.FFN_DOWN_EXP) + ".lora_a", A3)
        yield (nm(gguf.MODEL_TENSOR.FFN_DOWN_EXP) + ".lora_b", B3)
    else:
        raise ValueError(f"unexpected expert lora out dim {out_dim} for {name}")


'''

ANCHOR = "if __name__ == '__main__':"
OLD = """            def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
                dest = list(super().modify_tensors(data_torch, name, bid))"""
NEW = """            def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
                if ".mlp.experts" in name:
                    yield from _lora_experts_3d(data_torch, name, bid)
                    return
                dest = list(super().modify_tensors(data_torch, name, bid))"""


def main():
    ap = argparse.ArgumentParser(description="给 convert_lora_to_gguf.py 打 Qwen4 专家 LoRA 补丁")
    ap.add_argument("--src", default="convert_lora_to_gguf.py", help="llama.cpp 自带的转换脚本")
    ap.add_argument("--dst", default="convert_lora_qwen4.py", help="打补丁后的输出脚本")
    args = ap.parse_args()

    with io.open(args.src, encoding="utf-8") as f:
        src = f.read()

    assert src.count(ANCHOR) == 1, "没找到 __main__ 锚点，llama.cpp 版本可能变了"
    src = src.replace(ANCHOR, HELPER.lstrip("\n") + "\n" + ANCHOR, 1)

    assert src.count(OLD) == 1, "没找到 modify_tensors 锚点，llama.cpp 版本可能变了"
    src = src.replace(OLD, NEW, 1)

    with io.open(args.dst, "w", encoding="utf-8") as f:
        f.write(src)
    print("patched ->", args.dst)


if __name__ == "__main__":
    main()
