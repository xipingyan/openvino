# DraftBlockMask (ve1)

Builds the block-level top-k mask consumed by `BlockSparseAttention` from mean-pooled query/key windows and a static
local-window mask (FlashVSR draft attention). Ported from the FlashVSR OpenVINO fork
(`ov::op::internal::DraftBlockMask`, IR version `extension`, still readable through a read-only alias).

| Item | Value |
|---|---|
| Type / IR version | `DraftBlockMask` / `ve1` (alias `extension`) |
| C++ | `ov::op::extension::ve1::DraftBlockMask` |
| Attributes | `num_heads`, `seqlen`, `topk` (`-1` when runtime inputs), `batch_size`, `num_slots`, `key_cache_by_channel` |
| Output | boolean `[batch_size, num_heads, Nq, Nk]` |

## Semantics

Per head: `scores = mean(q_windows) · mean(k_windows)^T / sqrt(head_dim)`, masked by the tiled `local_mask [HW, HW]`,
softmax over key windows, then keep the top-k entries of each (head, temporal group of `HW` query rows).

## Forms (by input count)

Each input count is exactly one form, and the attributes must agree with it. The table is enforced identically by
`validate_and_infer_types()` and by the GPU provider `validate()`; an inconsistent IR is rejected instead of having its
attributes silently ignored.

| Inputs | Form | `seqlen` / `topk` | `num_slots` |
|---|---|---|---|
| 3 | `q_windows, k_windows, local_mask` | both `> 0` | `0` |
| 4 | `q_windows, k_ring_windows, k_cur_windows, local_mask` (dual source) | both `> 0` | `0` |
| 5 | `q_windows, k_windows, local_mask, seqlen, topk` | both `-1` (values come from the inputs) | `0` |
| 6 | `q_windows, k_ring_windows, k_cur_windows, local_mask, seqlen, topk` (dual source) | both `-1` | `0` |
| 7 | dual source + `valid_slots`: ring windows beyond `valid_slots * Nk_ring / num_slots` are masked | both `-1` | `> 0` |

Rejected combinations (`NodeValidationFailure` in the operation, unsupported in the provider):

- 3 / 4 inputs with `seqlen <= 0` or `topk <= 0`;
- 5 / 6 / 7 inputs with `seqlen != -1` or `topk != -1`;
- `num_slots != 0` unless there are 7 inputs, and `num_slots <= 0` with 7 inputs;
- a `u8` `k_ring_windows` unless there are 7 inputs.

In the 7-input form `k_ring_windows` may be the raw int8 cache `[1, Lk_cache, Hkv, E(+meta)]` shared with
`BlockSparseAttention` (same packing, `key_cache_by_channel`).

## GPU (CM provider `DraftBlockMask@ve1`)

Stages `pool_q`, `pool_k`, [`pool_k_cur`], `score_softmax`, `topk_mask`. `topk` / `valid_slots` are read on the host
before each execution; `pool_k` is skipped while `valid_slots == 0`. Requires CM JIT support, systolic arrays and f16
windows.

## CPU

`evaluate()` for floating point windows (no int8 cache).
