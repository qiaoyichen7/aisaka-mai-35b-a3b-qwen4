#!/usr/bin/env python3
"""修复 llama.cpp 的 qwen4exp LoRA 张量名：attn_qkv + attn_gate -> attn_qkv_gate

llama.cpp 的 qwen4exp 实现把线性注意力层的 QKV+gate 合并成了
attn_qkv_gate.weight（行序 Q 2048 | K 2048 | V 4096 | z/gate 4096），
而 PEFT 训出来的 LoRA 还是 attn_qkv / attn_gate 两个名字，直接挂会报
  LoRA tensor 'blk.0.attn_gate.weight' does not exist in base model

本脚本只重写 30 个线性注意力层的 4 个张量 -> 2 个张量，其余原样拷贝。
融合后 rank 32，alpha 仍是 16 -> llama.cpp scale = 16/32 = 0.5，
所以把 B 的数值乘 2 补偿，使实际增量与原版（rank 16，scale 1）一致。

用法：
  python scripts/fix_lora_qkv_gate.py \
      --src models/qwen4_mai_lora.gguf --dst models/qwen4_mai_lora_qkv_gate.gguf
"""
import argparse
import array
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SRC = os.path.join(ROOT, "models", "qwen4_mai_lora.gguf")
DEFAULT_DST = os.path.join(ROOT, "models", "qwen4_mai_lora_qkv_gate.gguf")
SRC = DEFAULT_SRC
DST = DEFAULT_DST
ALIGN = 32
F16 = 1


def rstr(f):
    n, = struct.unpack('<Q', f.read(8))
    return f.read(n).decode('utf-8')


def enc_str(s):
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def prod(xs):
    r = 1
    for x in xs:
        r *= x
    return r


def main():
    global SRC, DST
    ap = argparse.ArgumentParser(description="融合 qwen4exp LoRA 的 attn_qkv + attn_gate")
    ap.add_argument("--src", default=DEFAULT_SRC, help="convert_lora_to_gguf.py 导出的原始 LoRA GGUF")
    ap.add_argument("--dst", default=DEFAULT_DST, help="融合后的输出路径")
    args = ap.parse_args()
    SRC, DST = args.src, args.dst
    os.makedirs(os.path.dirname(os.path.abspath(DST)), exist_ok=True)

    f = open(SRC, 'rb')
    assert f.read(4) == b'GGUF', 'not gguf'
    ver, = struct.unpack('<I', f.read(4))
    assert ver == 3, ver
    tc, kvn = struct.unpack('<QQ', f.read(16))
    print('src tensors', tc, 'kv', kvn)

    # parse kv (only to validate; we re-encode the 6 known entries)
    kv = {}
    for _ in range(kvn):
        k = rstr(f)
        t, = struct.unpack('<I', f.read(4))
        if t == 8:
            kv[k] = rstr(f)
        elif t == 6:
            kv[k], = struct.unpack('<f', f.read(4))
        elif t == 4:
            kv[k], = struct.unpack('<I', f.read(4))
        else:
            raise ValueError(('kv type', t))
    print('kv:', kv)

    tensors = []
    for _ in range(tc):
        name = rstr(f)
        nd, = struct.unpack('<I', f.read(4))
        dims = struct.unpack('<%dQ' % nd, f.read(8 * nd))
        typ, = struct.unpack('<I', f.read(4))
        off, = struct.unpack('<Q', f.read(8))
        tensors.append((name, dims, typ, off))
    pos = f.tell()
    data_start = (pos + ALIGN - 1) // ALIGN * ALIGN
    fsize = os.path.getsize(SRC)
    # sanity
    last = max(o + prod(d) * 2 for _, d, _, o in tensors)
    assert data_start + last <= fsize, (data_start, last, fsize)

    # merge layers: any block with blk.N.attn_qkv.weight.lora_a
    merge_layers = sorted({int(n.split('.')[1]) for n, *_ in tensors if n.endswith('attn_qkv.weight.lora_a')})
    print('merge layers:', len(merge_layers), merge_layers[:5], '...')

    skip = set()
    entries = []  # (kind, out_name, out_dims, src_names)
    for name, dims, typ, off in tensors:
        if name.endswith('attn_qkv.weight.lora_a'):
            b = name.split('.')[1]
            p = 'blk.%s.' % b
            for suffix, sname in (('lora_a', 'attn_qkv'), ('lora_b', 'attn_gate')):
                pass
            skip.update({p + 'attn_qkv.weight.lora_b', p + 'attn_gate.weight.lora_a', p + 'attn_gate.weight.lora_b'})
            entries.append(('merged', p + 'attn_qkv_gate.weight.lora_a',
                            (dims[0], dims[1] * 2), typ,
                            [(p + 'attn_qkv.weight.lora_a', p + 'attn_qkv.weight.lora_a'),
                             (p + 'attn_gate.weight.lora_a', p + 'attn_gate.weight.lora_a')]))
            entries.append(('merged', p + 'attn_qkv_gate.weight.lora_b',
                            (dims[1] * 2, 0), typ,
                            [(p + 'attn_qkv.weight.lora_b', p + 'attn_qkv.weight.lora_b'),
                             (p + 'attn_gate.weight.lora_b', p + 'attn_gate.weight.lora_b')]))
            continue
        if name in skip:
            continue
        entries.append(('copy', name, dims, typ, (name,)))

    # fix merged lora_b dims (ne0=rank*2, ne1=out)
    info = {n: (d, t, o) for n, d, t, o in tensors}
    for i, e in enumerate(entries):
        if e[0] == 'merged' and e[1].endswith('lora_b'):
            p = 'blk.%s.' % e[1].split('.')[1]
            qkv_d = info[p + 'attn_qkv.weight.lora_b'][0]
            gate_d = info[p + 'attn_gate.weight.lora_b'][0]
            rank = qkv_d[0]
            entries[i] = ('merged', e[1], (rank * 2, qkv_d[1] + gate_d[1]), e[3], e[4])

    for e in entries:
        if e[0] == 'merged':
            break
    print('entries', len(entries))
    print('example merged:', [e for e in entries if e[0] == 'merged'][:2])

    # offsets
    offs = []
    cur = 0
    for e in entries:
        offs.append(cur)
        sz = prod(e[2]) * 2
        cur += (sz + ALIGN - 1) // ALIGN * ALIGN
    total_data = cur

    # ---- write ----
    out = open(DST, 'wb')
    out.write(b'GGUF')
    out.write(struct.pack('<I', 3))
    out.write(struct.pack('<QQ', len(entries), 6))
    out.write(enc_str('general.architecture') + struct.pack('<I', 8) + enc_str('qwen4exp'))
    out.write(enc_str('general.type') + struct.pack('<I', 8) + enc_str('adapter'))
    out.write(enc_str('adapter.type') + struct.pack('<I', 8) + enc_str('lora'))
    out.write(enc_str('general.name') + struct.pack('<I', 8) + enc_str('Lora_Final_qkv_gate'))
    out.write(enc_str('adapter.lora.alpha') + struct.pack('<I', 6) + struct.pack('<f', float(kv.get('adapter.lora.alpha', 16.0))))
    out.write(enc_str('general.quantization_version') + struct.pack('<I', 4) + struct.pack('<I', 2))

    for i, e in enumerate(entries):
        nd = len(e[2])
        out.write(enc_str(e[1]))
        out.write(struct.pack('<I', nd))
        out.write(struct.pack('<%dQ' % nd, *e[2]))
        out.write(struct.pack('<I', e[3]))
        out.write(struct.pack('<Q', offs[i]))
    pos = out.tell()
    pad = (pos + ALIGN - 1) // ALIGN * ALIGN - pos
    out.write(b'\x00' * pad)
    dstart = out.tell()
    print('new data_start', dstart, 'expected entries', len(entries))

    def read_src(name):
        d, t, o = info[name]
        f.seek(data_start + o)
        return f.read(prod(d) * 2)

    for i, e in enumerate(entries):
        target = dstart + offs[i]
        cur = out.tell()
        if cur < target:
            out.write(b'\x00' * (target - cur))
        if e[0] == 'copy':
            name = e[1]
            d, t, o = info[name]
            n = prod(d) * 2
            f.seek(data_start + o)
            left = n
            while left > 0:
                chunk = f.read(min(8 << 20, left))
                out.write(chunk)
                left -= len(chunk)
        else:
            nm = e[1]
            if nm.endswith('lora_a'):
                a1 = read_src(e[4][0][0])
                a2 = read_src(e[4][1][0])
                in_dim = e[2][0]
                r = e[2][1] // 2
                row_in = r * 2          # bytes per input row per source
                row_out = r * 2 * 2     # merged
                for j in range(in_dim):
                    out.write(a1[j * row_in:(j + 1) * row_in])
                    out.write(a2[j * row_in:(j + 1) * row_in])
            else:
                raw1 = read_src(e[4][0][0])
                raw2 = read_src(e[4][1][0])
                n1 = len(raw1) // 2
                n2 = len(raw2) // 2
                v1 = struct.unpack('<%de' % n1, raw1)
                v2 = struct.unpack('<%de' % n2, raw2)
                b1 = struct.pack('<%de' % n1, *[x * 2.0 for x in v1])
                b2 = struct.pack('<%de' % n2, *[x * 2.0 for x in v2])
                rank = e[2][0] // 2
                o1 = len(b1) // (rank * 2)   # number of out rows in qkv part
                o2 = len(b2) // (rank * 2)   # number of out rows in gate part
                rbytes = rank * 2
                z = b'\x00' * rbytes
                for j in range(o1):
                    out.write(b1[j * rbytes:(j + 1) * rbytes])
                    out.write(z)
                for j in range(o2):
                    out.write(z)
                    out.write(b2[j * rbytes:(j + 1) * rbytes])
        assert out.tell() == dstart + offs[i] + prod(e[2]) * 2, (e[1], out.tell())
        sz = prod(e[2]) * 2
        npad = ((sz + ALIGN - 1) // ALIGN * ALIGN) - sz
        if npad:
            out.write(b'\x00' * npad)

    out.close()
    print('wrote', DST, os.path.getsize(DST), 'bytes')


if __name__ == '__main__':
    main()
