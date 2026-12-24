#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Generate independent PyTorch / FlashVSR-fork golden fixtures for G3 GPU tests.

Equations mirror FlashVSR `diffsynth/models/wan_video_dit.py`
(`generate_draft_block_mask` and `block_sparse_attn_func`). Run with PyTorch >= 2.0:

    python3 src/extension/tools/generate_flashvsr_golden.py \
        --out src/extension/tests/flashvsr_pytorch_golden.hpp
"""

import argparse
import math
import struct
import torch


def f16_bits(t: torch.Tensor) -> list[int]:
    raw = t.detach().cpu().to(torch.float16).contiguous().view(torch.uint16).flatten().tolist()
    return [int(x) for x in raw]


def f32_vals(t: torch.Tensor) -> list[float]:
    return [float(x) for x in t.detach().cpu().to(torch.float32).contiguous().flatten().tolist()]


def u8_vals(t: torch.Tensor) -> list[int]:
    return [int(x) for x in t.detach().cpu().to(torch.uint8).contiguous().flatten().tolist()]


def pytorch_bsa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, block_q: int, block_kv: int,
                scale: float) -> torch.Tensor:
    """Block-sparse attention reference in PyTorch float32.
    q: [B, Lq, Hq, E], k/v: [B, Lk, Hkv, E], mask: [B, Hq, Nqb, Nkb] (bool/u8).
    """
    B, Lq, Hq, E = q.shape
    _, Lk, Hkv, _ = k.shape
    assert Hq % Hkv == 0
    g = Hq // Hkv
    qf = q.float().permute(0, 2, 1, 3)  # [B, Hq, Lq, E]
    kf = k.float().repeat_interleave(g, dim=2).permute(0, 2, 1, 3)  # [B, Hq, Lk, E]
    vf = v.float().repeat_interleave(g, dim=2).permute(0, 2, 1, 3)  # [B, Hq, Lk, E]

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale  # [B, Hq, Lq, Lk]
    token_mask = mask.bool().repeat_interleave(block_q, dim=2).repeat_interleave(block_kv, dim=3)
    token_mask = token_mask[:, :, :Lq, :Lk]
    scores = scores.masked_fill(~token_mask, float("-inf"))
    all_masked = ~token_mask.any(dim=-1, keepdim=True)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(all_masked, torch.zeros_like(probs), probs)
    out = torch.matmul(probs, vf)  # [B, Hq, Lq, E]
    return out.permute(0, 2, 1, 3).contiguous()


def pytorch_draft_block_mask(q_w: torch.Tensor, k_ring_w: torch.Tensor, k_cur_w: torch.Tensor,
                             local_mask: torch.Tensor, num_heads: int, topk: int, num_slots: int,
                             valid_slots: int) -> torch.Tensor:
    """Dual-source DraftBlockMask matching FlashVSR `wan_video_dit.py:generate_draft_block_mask`."""
    # q_w: [Nq, block_s, H*D], k_ring_w: [Nk_ring, block_s, H*D], k_cur_w: [Nk_cur, block_s, H*D]
    Nq, _, HD = q_w.shape
    Nk_ring = k_ring_w.shape[0]
    Nk_cur = k_cur_w.shape[0]
    D = HD // num_heads
    HW = local_mask.shape[0]
    seqlen = Nq // HW

    avg_q = q_w.float().mean(dim=1).view(Nq, num_heads, D).permute(1, 0, 2)  # [H, Nq, D]
    avg_kr = k_ring_w.float().mean(dim=1).view(Nk_ring, num_heads, D).permute(1, 0, 2)
    avg_kc = k_cur_w.float().mean(dim=1).view(Nk_cur, num_heads, D).permute(1, 0, 2)
    avg_k = torch.cat([avg_kr, avg_kc], dim=1)  # [H, Nk_ring + Nk_cur, D]

    scores = torch.einsum("hld,hmd->hlm", avg_q, avg_k) / math.sqrt(D)

    # Tile local_mask [HW, HW] to [Nq, Nk_ring + Nk_cur]
    rep_q = Nq // HW
    rep_k = (Nk_ring + Nk_cur) // HW
    lm = local_mask.bool().unsqueeze(1).unsqueeze(0).repeat(rep_q, 1, rep_k, 1)
    lm = lm.reshape(Nq, Nk_ring + Nk_cur).unsqueeze(0).expand(num_heads, -1, -1)

    # Mask inactive ring slots (>= valid_slots * windows_per_slot and < Nk_ring)
    windows_per_slot = Nk_ring // num_slots
    valid_ring_windows = valid_slots * windows_per_slot
    valid_col = torch.ones(Nk_ring + Nk_cur, dtype=torch.bool)
    if valid_ring_windows < Nk_ring:
        valid_col[valid_ring_windows:Nk_ring] = False
    lm = lm & valid_col.view(1, 1, -1)

    scores = scores.masked_fill(~lm, float("-inf"))
    attn_map = torch.softmax(scores, dim=-1)
    # Reshape to [H * seqlen, HW, Nk] and apply strict '>' topk threshold
    flat = attn_map.view(num_heads * seqlen, HW * (Nk_ring + Nk_cur))
    apply_topk = min(flat.shape[1] - 1, topk)
    thresholds = torch.topk(flat, k=apply_topk + 1, dim=1, largest=True).values[:, -1:]
    mask = (flat > thresholds).view(1, num_heads, Nq, Nk_ring + Nk_cur).to(torch.uint8)
    return mask


def fmt_u16_array(name: str, vals: list[int]) -> str:
    lines = [f"inline constexpr uint16_t {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), 12):
        chunk = ", ".join(f"0x{v:04x}" for v in vals[i:i + 12])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def fmt_u8_array(name: str, vals: list[int]) -> str:
    lines = [f"inline constexpr uint8_t {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), 16):
        chunk = ", ".join(str(v) for v in vals[i:i + 16])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def fmt_f32_array(name: str, vals: list[float]) -> str:
    lines = [f"inline constexpr float {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), 8):
        chunk = ", ".join(f"{v:.7g}f" for v in vals[i:i + 8])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.manual_seed(2026)

    # 1. BlockSparseAttention fp16 golden (B=1, Lq=128, Lk=256, Hq=1, Hkv=1, E=64, block=128)
    q1 = (torch.randn(1, 128, 1, 64) * 0.5).to(torch.float16)
    k1 = (torch.randn(1, 256, 1, 64) * 0.5).to(torch.float16)
    v1 = (torch.randn(1, 256, 1, 64) * 0.5).to(torch.float16)
    m1 = torch.tensor([[[[1, 0]]]], dtype=torch.uint8)  # [1, 1, 1, 2]
    scale1 = 1.0 / math.sqrt(64.0)
    out1 = pytorch_bsa(q1, k1, v1, m1, block_q=128, block_kv=128, scale=scale1)

    # 2. BlockSparseAttentionWithCacheWrite 2-chunk streaming golden (B=1, Lq=128, Lk_cache=256 (2 slots x 128), Lk_cur=128, H=1, E=64, block=128)
    kc0 = (torch.randn(1, 256, 1, 64) * 0.4).to(torch.float16)
    vc0 = (torch.randn(1, 256, 1, 64) * 0.4).to(torch.float16)
    q_c1 = (torch.randn(1, 128, 1, 64) * 0.5).to(torch.float16)
    k_c1 = (torch.randn(1, 128, 1, 64) * 0.5).to(torch.float16)
    v_c1 = (torch.randn(1, 128, 1, 64) * 0.5).to(torch.float16)
    m_c1 = torch.tensor([[[[1, 1, 1]]]], dtype=torch.uint8)  # [1, 1, 1, 3]
    out_c1 = pytorch_bsa(q_c1, torch.cat([kc0, k_c1], dim=1), torch.cat([vc0, v_c1], dim=1), m_c1, 128, 128, scale1)

    # After chunk 1 writes slot 0: kc1[:, 0:128] = k_c1, vc1[:, 0:128] = v_c1
    kc1 = kc0.clone()
    vc1 = vc0.clone()
    kc1[:, 0:128, :, :] = k_c1
    vc1[:, 0:128, :, :] = v_c1

    q_c2 = (torch.randn(1, 128, 1, 64) * 0.5).to(torch.float16)
    k_c2 = (torch.randn(1, 128, 1, 64) * 0.5).to(torch.float16)
    v_c2 = (torch.randn(1, 128, 1, 64) * 0.5).to(torch.float16)
    m_c2 = torch.tensor([[[[1, 1, 1]]]], dtype=torch.uint8)  # [1, 1, 1, 3]
    out_c2 = pytorch_bsa(q_c2, torch.cat([kc1, k_c2], dim=1), torch.cat([vc1, v_c2], dim=1), m_c2, 128, 128, scale1)

    # 3. DraftBlockMask dual-source + valid_slots golden
    # H=2, D=64, block_s=8, Nq=4, Nk_ring=8 (num_slots=4, valid_slots=2), Nk_cur=4, HW=2, topk=3
    dbm_q = (torch.randn(4, 8, 128) * 0.6).to(torch.float16)
    dbm_kr = (torch.randn(8, 8, 128) * 0.6).to(torch.float16)
    dbm_kc = (torch.randn(4, 8, 128) * 0.6).to(torch.float16)
    dbm_lm = torch.tensor([[1, 1], [1, 1]], dtype=torch.uint8)
    dbm_out = pytorch_draft_block_mask(dbm_q, dbm_kr, dbm_kc, dbm_lm, num_heads=2, topk=3, num_slots=4, valid_slots=2)

    parts = [
        "// Copyright (C) 2018-2026 Intel Corporation",
        "// SPDX-License-Identifier: Apache-2.0",
        "//",
        f"// Auto-generated by src/extension/tools/generate_flashvsr_golden.py using PyTorch {torch.__version__}.",
        "// Do not edit by hand.",
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace ov::extension::test::golden {",
        "",
        "// --- Case 1: BlockSparseAttention (fp16, B=1, Lq=128, Lk=256, Hq=1, Hkv=1, E=64, block=128) ---",
        fmt_u16_array("kBsaFp16Q", f16_bits(q1)),
        fmt_u16_array("kBsaFp16K", f16_bits(k1)),
        fmt_u16_array("kBsaFp16V", f16_bits(v1)),
        fmt_u8_array("kBsaFp16Mask", u8_vals(m1)),
        fmt_f32_array("kBsaFp16Out", f32_vals(out1)),
        "",
        "// --- Case 2: BlockSparseAttentionWithCacheWrite 2-chunk streaming (B=1, Lq=128, Lk_cache=256, Lk_cur=128, H=1, E=64, block=128) ---",
        fmt_u16_array("kCwCacheK0", f16_bits(kc0)),
        fmt_u16_array("kCwCacheV0", f16_bits(vc0)),
        fmt_u16_array("kCwQ1", f16_bits(q_c1)),
        fmt_u16_array("kCwKCur1", f16_bits(k_c1)),
        fmt_u16_array("kCwVCur1", f16_bits(v_c1)),
        fmt_u8_array("kCwMask1", u8_vals(m_c1)),
        fmt_f32_array("kCwOut1", f32_vals(out_c1)),
        fmt_u16_array("kCwQ2", f16_bits(q_c2)),
        fmt_u16_array("kCwKCur2", f16_bits(k_c2)),
        fmt_u16_array("kCwVCur2", f16_bits(v_c2)),
        fmt_u8_array("kCwMask2", u8_vals(m_c2)),
        fmt_f32_array("kCwOut2", f32_vals(out_c2)),
        "",
        "// --- Case 3: DraftBlockMask dual-source + valid_slots (H=2, D=64, block_s=8, Nq=4, Nk_ring=8, Nk_cur=4, HW=2, slots=4, valid=2, topk=3) ---",
        fmt_u16_array("kDbmQ", f16_bits(dbm_q)),
        fmt_u16_array("kDbmKRing", f16_bits(dbm_kr)),
        fmt_u16_array("kDbmKCur", f16_bits(dbm_kc)),
        fmt_u8_array("kDbmLocalMask", u8_vals(dbm_lm)),
        fmt_u8_array("kDbmExpectedMask", u8_vals(dbm_out)),
        "",
        "}  // namespace ov::extension::test::golden",
        "",
    ]

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"Generated {args.out} with PyTorch {torch.__version__}")


if __name__ == "__main__":
    main()
