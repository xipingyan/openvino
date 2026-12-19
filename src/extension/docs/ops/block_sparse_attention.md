# BlockSparseAttention (ve1)

Scaled dot-product attention restricted to a block sparsity pattern (FlashVSR `block_sparse_attn_func`).
Ported from the FlashVSR OpenVINO fork (`ov::op::internal::BlockSparseAttention`, IR version `extension`,
which is still readable through `LegacyUpgradeOpExtension`, see below).

| Item | Value |
|---|---|
| Type / IR version | `BlockSparseAttention`, `BlockSparseAttentionWithCacheWrite` / `ve1` (legacy `extension` is readable) |
| C++ | `ov::op::extension::ve1::BlockSparseAttention`, `ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite` |
| Layout | query/key/value `[B, L, H, D]` (heads inner) |
| Attributes | `block_size_q`, `block_size_kv`, `causal`, `key_cache_by_channel` (the same on both classes) |
| Output | `[B, Lq, Hq, Ev]`, query element type |
| GPU provider | `BlockSparseAttention@ve1`, `BlockSparseAttentionWithCacheWrite@ve1` |

## Forms (fixed arity per class)

There is no `write_to_cache` attribute: the cache write-back is its own operation class, so each class has a fixed
input arity and the input count always identifies the form. The table is enforced identically by
`validate_and_infer_types()` and by the GPU provider `validate()` (an inconsistent IR is rejected instead of having
inputs silently ignored).

| Class | Inputs | Form |
|---|---|---|
| `BlockSparseAttention` (read only) | 4 / 5 | `query, key, value, block_mask [, scale]` |
| `BlockSparseAttention` (read only) | 6 / 7 | `query, key_cache, value_cache, key_cur, value_cur, block_mask [, scale]` (dual source: as if K/V were `concat(cache, cur)` along L) |
| `BlockSparseAttentionWithCacheWrite` | 7 / 8 | dual source `[, scale], write_indices`: after attention, `key_cur` / `value_cur` are written in place into `key_cache` / `value_cache` at slots `write_indices` (declared `ArgKind::INOUT`) |

Rejected combinations (`NodeValidationFailure` in the operation, unsupported in the provider):

- `BlockSparseAttention` with any other count than 4/5/6/7 (in particular 8, and the 7-input write-back form);
- `BlockSparseAttentionWithCacheWrite` with any other count than 7/8;
- a `u8` `key_cache` with a non-`u8` `value_cache` (the int8 cache compresses both);
- `write_indices` that is not `i32` / `i64` (rank 1), `scale` that is not rank 0 floating point.

The int8 (`u8`) cache is accepted by both classes (dtype-driven); only `BlockSparseAttentionWithCacheWrite` can write it
back. `BlockSparseAttention::has_evaluate()` is false for a compressed cache (no host reference for the packed layout),
and `BlockSparseAttentionWithCacheWrite::has_evaluate()` is always false (no host reference for the in-place write).

`block_mask` is `[Bm, Hm, ceil(Lq/bq), num_kv_blocks]` boolean (or u8); for the dual source form cache columns come
first. At the operation and reference level `Bm` is in `{1, B}` and `Hm` is in `{1, Hkv, Hq}` (broadcast); the GPU
provider is narrower (see below). `key_cache` / `value_cache` may be `u8` (int8 KV cache, write-back form only):
per-token affine scale/zero-point pairs are packed after the data (`get_packed_cache_last_dim()`);
`key_cache_by_channel` selects per-channel groups of 16 tokens for K (ignored unless the cache is `u8`).

## Legacy IRs (`extension`)

IRs exported by the FlashVSR fork carry `version="extension"` and selected the variant by input count (and, for the
attention, by a `write_to_cache` attribute). They are read by `LegacyUpgradeOpExtension`
(`src/extension/src/ops/legacy_upgrade.hpp`), whose `create()` builds **one** canonical `ve1` node with the same output
count and order:

- `BlockSparseAttention` (legacy): 4/5/6/7 inputs without `write_to_cache` → `ve1::BlockSparseAttention`; 7/8 inputs
  with `write_to_cache="true"` → `ve1::BlockSparseAttentionWithCacheWrite`. The new mode attributes are set explicitly by
  the upgrade, never required from the old XML.
- `DraftBlockMask` (legacy): 3/4 inputs are the attribute forms; 5/6/7 inputs are the runtime forms and upgrade
  port-for-port, keeping the validated `seqlen` placeholder input (Scheme B, see `draft_block_mask.md`).

Serialization always writes `ve1`: the legacy version is read-only.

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
- Dual source: `prefill_multisource`, then `cache_write_k` / `cache_write_v` for
  `BlockSparseAttentionWithCacheWrite`.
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
