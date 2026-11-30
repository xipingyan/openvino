# BlockSparseAttention (ve1)

Scaled dot-product attention restricted to a block sparsity pattern (FlashVSR `block_sparse_attn_func`).
Ported from the FlashVSR OpenVINO fork (`ov::op::internal::BlockSparseAttention`, IR version `extension`,
which is still readable through a read-only alias).

| Item | Value |
|---|---|
| Type / IR version | `BlockSparseAttention` / `ve1` (alias `extension`) |
| C++ | `ov::op::extension::ve1::BlockSparseAttention` |
| Layout | query/key/value `[B, L, H, D]` (heads inner) |
| Attributes | `block_size_q`, `block_size_kv`, `causal`, `write_to_cache`, `key_cache_by_channel` |
| Output | `[B, Lq, Hq, Ev]`, query element type |

## Forms (by input count)

| Inputs | Form |
|---|---|
| 4 / 5 | `query, key, value, block_mask [, scale]` |
| 6 / 7 | `query, key_cache, value_cache, key_cur, value_cur, block_mask [, scale]` (dual source: as if K/V were `concat(cache, cur)` along L) |
| 7 / 8 | dual source `[, scale], write_indices` with `write_to_cache = true`: after attention, `key_cur` / `value_cur` are written in place into `key_cache` / `value_cache` at slots `write_indices` |

`block_mask` is `[Bm, Hm, ceil(Lq/bq), num_kv_blocks]` boolean (or u8); for the dual source form cache columns come
first. `key_cache` / `value_cache` may be `u8` (int8 KV cache, write-back form only): per-token affine scale/zero-point
pairs are packed after the data (`get_packed_cache_last_dim()`); `key_cache_by_channel` selects per-channel groups of 16
tokens for K.

## GPU (CM provider `BlockSparseAttention@ve1`)

- Requires CM JIT support and systolic arrays; f16 query/key/value; `block_size_q == block_size_kv` in {128, 256};
  dense `block_mask` (`Bm == B`, `Hm == Hq`); `Ev == E`.
- Single source: prefill kernel, or split-KV decode + finalization when `Lq == 1` (decode ignores `block_mask`, as in
  the fork).
- Dual source: `prefill_multisource`, then `cache_write_k` / `cache_write_v` when `write_to_cache`.
  `key_cache` / `value_cache` must be `Parameter`s (bind remote tensors to keep the cache on the device).

## CPU

`evaluate()` implements the attention output for floating point K/V (no write-back, no int8 cache).
