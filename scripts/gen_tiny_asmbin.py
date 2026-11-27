#!/usr/bin/env python3
"""
Generate a tiny, valid deterministic .asmbin model (v1 FP32 scales or v2 FP16 scales)
for CI smoke testing Phase 1 (asm-llm) and Phase 2 (02-baremetal-os) without
downloading 614 MiB weights on every push.
"""

import argparse
import os
import struct
import numpy as np

MAGIC = b"ASML"
VERSION_V1 = 1
VERSION_V2 = 2
FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
HEADER_SIZE = 128
TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS
HT_MASK = HT_SIZE - 1


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def quantize_q8_0_row_split(w: np.ndarray, scale_dtype: str) -> bytes:
    M, K = w.shape
    assert K % 32 == 0
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32)
    amax = np.max(np.abs(blocks), axis=2)
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    if scale_dtype == "fp16":
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    else:
        inv = np.where(scale_f32 > 0.0, np.float32(1.0) / scale_f32, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f32.astype("<f4").view(np.uint8).reshape(M, nb * 4)
    return np.concatenate([q.reshape(M, K).view(np.uint8), s_bytes], axis=1).tobytes()


def build_tiny_tokenizer(vocab_size: int = 256) -> bytes:
    byte_to_tok = np.arange(256, dtype=np.uint32)
    tok_offsets = np.arange(vocab_size + 1, dtype=np.uint32)
    tok_bytes = bytes(range(256)) + b"" * max(0, vocab_size - 256)
    ht_arr = np.zeros(
        HT_SIZE,
        dtype=np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")]),
    )
    ht_arr["rank"] = 0xFFFFFFFF
    ht_bytes = ht_arr.tobytes()

    off_b2t = TOK_HEADER_SIZE
    off_offs = align64(off_b2t + byte_to_tok.nbytes)
    off_bytes = align64(off_offs + tok_offsets.nbytes)
    off_ht = align64(off_bytes + len(tok_bytes))
    total = align64(off_ht + len(ht_bytes))

    buf = bytearray(total)
    struct.pack_into("<QQQQ", buf, 0, off_b2t, off_offs, off_bytes, off_ht)
    buf[off_b2t : off_b2t + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_offs : off_offs + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_bytes : off_bytes + len(tok_bytes)] = tok_bytes
    buf[off_ht : off_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale-dtype", choices=["fp16", "fp32"], default="fp16")
    args = ap.parse_args()

    rng = np.random.default_rng(42)
    use_fp16 = args.scale_dtype == "fp16"
    version = VERSION_V2 if use_fp16 else VERSION_V1

    dim = 64
    hidden_dim = 128
    n_layers = 1
    n_heads = 2
    n_kv_heads = 1
    head_dim = 64
    vocab_size = 256
    max_seq_len = 256
    rms_eps = 1e-6
    rope_theta = 10000.0
    eos_1 = 0xFFFFFFFF
    eos_2 = 0xFFFFFFFF

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tok_blob = build_tiny_tokenizer(vocab_size)

    with open(args.out, "wb") as out:
        out.write(b"\x00" * HEADER_SIZE)

        off_tokenizer = pad64(out)
        out.write(tok_blob)

        off_embed = pad64(out)
        emb = rng.normal(0.0, 0.2, size=(vocab_size, dim)).astype(np.float32)
        out.write(quantize_q8_0_row_split(emb, args.scale_dtype))

        off_layers = pad64(out)
        layer_start = pad64(out)
        # in_norm, q_norm, k_norm, post_norm
        out.write(np.ones(dim, dtype="<f4").tobytes())
        out.write(np.ones(head_dim, dtype="<f4").tobytes())
        out.write(np.ones(head_dim, dtype="<f4").tobytes())
        out.write(np.ones(dim, dtype="<f4").tobytes())

        for shape in [
            (n_heads * head_dim, dim),
            (n_kv_heads * head_dim, dim),
            (n_kv_heads * head_dim, dim),
            (dim, n_heads * head_dim),
            (hidden_dim, dim),
            (hidden_dim, dim),
            (dim, hidden_dim),
        ]:
            pad64(out)
            mat = rng.normal(0.0, 0.1, size=shape).astype(np.float32)
            out.write(quantize_q8_0_row_split(mat, args.scale_dtype))

        layer_end = pad64(out)
        layer_stride = layer_end - layer_start

        off_final_norm = pad64(out)
        out.write(np.ones(dim, dtype="<f4").tobytes())
        file_size = pad64(out)

        flags = FLAG_TIED_EMB | FLAG_QK_NORM | (FLAG_FP16_SCALES if use_fp16 else 0)
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQ16s",
            MAGIC,
            version,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rms_eps,
            rope_theta,
            eos_1,
            eos_2,
            HT_MASK,
            flags,
            off_tokenizer,
            off_embed,
            off_layers,
            layer_stride,
            off_final_norm,
            file_size,
            b"\x00" * 16,
        )
        out.seek(0)
        out.write(header)

    print(f"Generated {args.out} ({file_size:,} bytes, v{version}, {args.scale_dtype})")


if __name__ == "__main__":
    main()
