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

## Forms (by input count and `write_to_cache`)

The input count and the `write_to_cache` attribute together select exactly one form. The table is enforced identically
by `validate_and_infer_types()` and by the GPU provider `validate()` (an inconsistent IR is rejected instead of having
inputs silently ignored).

| Inputs | `write_to_cache` | Form |
|---|---|---|
| 4 / 5 | `false` | `query, key, value, block_mask [, scale]` |
| 6 / 7 | `false` | `query, key_cache, value_cache, key_cur, value_cur, block_mask [, scale]` (dual source: as if K/V were `concat(cache, cur)` along L) |
| 7 / 8 | `true` | dual source `[, scale], write_indices`: after attention, `key_cur` / `value_cur` are written in place into `key_cache` / `value_cache` at slots `write_indices` |

Rejected combinations (`NodeValidationFailure` in the operation, unsupported in the provider):

- 8 inputs with `write_to_cache = false` (the two extra inputs would be ignored);
- `write_to_cache = true` with fewer than 7 inputs (no dual source / no `write_indices`);
- `u8` `key_cache` / `value_cache` without `write_to_cache` (the int8 cache is defined for the write-back form only);
- a `u8` `key_cache` with a non-`u8` `value_cache` (the int8 cache compresses both).

7 inputs are ambiguous by count alone (`scale` without write-back vs. `write_indices` without scale); `write_to_cache`
resolves it, and the rank / element type checks of `scale` (rank 0, floating point) and `write_indices` (rank 1,
i32 / i64) enforce it.

`block_mask` is `[Bm, Hm, ceil(Lq/bq), num_kv_blocks]` boolean (or u8); for the dual source form cache columns come
first. At the operation and reference level `Bm` is in `{1, B}` and `Hm` is in `{1, Hkv, Hq}` (broadcast); the GPU
provider is narrower (see below). `key_cache` / `value_cache` may be `u8` (int8 KV cache, write-back form only):
per-token affine scale/zero-point pairs are packed after the data (`get_packed_cache_last_dim()`);
`key_cache_by_channel` selects per-channel groups of 16 tokens for K (ignored unless the cache is `u8`).

## GPU (CM provider `BlockSparseAttention@ve1`)

- Requires CM JIT support and systolic arrays; f16 query/key/value; `block_size_q == block_size_kv` in {128, 256};
  `Ev == E`.
- `block_mask` must be dense: the GPU requires `Bm == B` and `Hm == Hq`, while the operation and the reference accept
  `Bm` in `{1, B}` and `Hm` in `{1, Hkv, Hq}`. A node with a broadcast mask is valid in the model but is reported as
  unsupported by the GPU plugin (`query_model`), and compiling the model for the GPU throws. The same applies to the
  other device limits (f16 only, block size 128 / 256, no causal dual source). FlashVSR always feeds the dense
  `DraftBlockMask` output.
- Single source: prefill kernel, or split-KV decode + finalization when `Lq == 1`. Both honor `block_mask` and
  `causal` (top-left aligned: query `i` attends keys `j <= i`).
- Dual source: `prefill_multisource`, then `cache_write_k` / `cache_write_v` when `write_to_cache`.
  `causal = true` is not supported (rejected, the node is reported as unsupported).
  Write-back form: `key_cache` / `value_cache` are `ArgKind::INOUT` arguments of the cache write stages. The GPU plugin
  fails the compilation unless each of them is produced directly by a `Parameter` or a `ReadValue` (no `Convert` or
  other operation in between, so an f32 model whose caches the plugin would convert to f16 is rejected), keeps the
  element type the operation sees, and every other reader of that `Parameter` (for example `DraftBlockMask`) is an
  ancestor of the operation. At inference the bound tensor must be used directly by the plugin: a remote tensor or a
  USM host tensor of the compiled model's context (also the tensor taken from the infer request); a tensor the plugin
  has to copy (a plain host tensor, on any device) is rejected, because the write would hit the copy.

## CPU

`evaluate()` implements the attention output for floating point K/V. `has_evaluate()` is false for the int8
cache and for the write-back form (`evaluate()` never writes the cache).
