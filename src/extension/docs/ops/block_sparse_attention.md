# BlockSparseAttention (ve1)

Scaled dot-product attention restricted to a block sparsity pattern (FlashVSR `block_sparse_attn_func`).
Ported from the FlashVSR OpenVINO fork (`ov::op::internal::BlockSparseAttention`, IR version `extension`,
which is still readable through `LegacyUpgradeOpExtension`, see below).

Three operation classes share this spec, each with a **fixed** input arity (no optional input, `scale` is mandatory):

| Item | Value |
|---|---|
| Type / IR version | `BlockSparseAttention`, `DualSourceBlockSparseAttention`, `BlockSparseAttentionWithCacheWrite` / `ve1` (legacy `extension` is readable) |
| C++ | `ov::op::extension::ve1::BlockSparseAttention`, `ov::op::extension::ve1::DualSourceBlockSparseAttention`, `ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite` |
| Layout | query/key/value `[B, L, H, D]` (heads inner) |
| Attributes | `block_size_q`, `block_size_kv`, `causal`; `key_cache_by_channel` on `BlockSparseAttentionWithCacheWrite` only |
| Output | `[B, Lq, Hq, Ev]`, query element type |
| GPU provider | `BlockSparseAttention@ve1`, `DualSourceBlockSparseAttention@ve1`, `BlockSparseAttentionWithCacheWrite@ve1` |

## Forms (fixed arity per class)

There is no `write_to_cache` attribute: the cache write-back is its own operation class, so each class has one fixed
input arity. The table is enforced identically by `validate_and_infer_types()` and by the GPU provider `validate()` (an
inconsistent IR is rejected instead of having inputs silently ignored).

| Class | Inputs | Layout |
|---|---|---|
| `BlockSparseAttention` (single source, read only) | 5 | `query, key, value, block_mask, scale` |
| `DualSourceBlockSparseAttention` (dual source, read only) | 7 | `query, key_cache, value_cache, key_cur, value_cur, block_mask, scale` (as if K/V were `concat(cache, cur)` along L) |
| `BlockSparseAttentionWithCacheWrite` (dual source, write-back) | 8 | `query, key_cache, value_cache, key_cur, value_cur, block_mask, scale, write_indices`: after attention, `key_cur` / `value_cur` are written in place into `key_cache` / `value_cache` at slots `write_indices` (declared `ArgKind::INOUT`) |

`scale` is a mandatory scalar floating-point input (rank 0): `1/sqrt(E)` is what a caller passes for the conventional
scaling; a legacy IR without a `scale` input is upgraded with a synthesized `1/sqrt(E)` constant.

Rejected combinations (`NodeValidationFailure` in the operation, unsupported in the provider):

- any input count other than the one of the class (5 / 7 / 8);
- `write_indices` that is not `i32` / `i64` (rank 1), `scale` that is not rank 0 floating point;
- a `u8` `key_cache` with a non-`u8` `value_cache` (the int8 cache compresses both);
- a `u8` cache on `BlockSparseAttention` / `DualSourceBlockSparseAttention`: the int8 compressed cache and
  `key_cache_by_channel` exist only on `BlockSparseAttentionWithCacheWrite`.

`BlockSparseAttentionWithCacheWrite::has_evaluate()` is always false (no host reference for the in-place write nor for the
packed int8 layout); the read-only classes evaluate on the host for floating point inputs.

`block_mask` is `[Bm, Hm, ceil(Lq/bq), num_kv_blocks]` boolean (or u8); for the dual source forms cache columns come
first. `Bm` is in `{1, B}` (`1` broadcasts one mask across the batch: `DraftBlockMask` produces a single batch slice) and
`Hm` is in `{1, Hkv, Hq}` at the operation and reference level; the GPU provider is narrower (see below).
`key_cache` / `value_cache` of `BlockSparseAttentionWithCacheWrite` may be `u8` (int8 KV cache): per-token affine
scale/zero-point pairs are packed after the data (`get_packed_cache_last_dim()`); `key_cache_by_channel` selects
per-channel groups of 16 tokens for K (ignored unless the cache is `u8`).

## Legacy IRs (`extension`)

IRs exported by the FlashVSR fork carry `version="extension"` and selected the variant by input count (and, for the
attention, by a `write_to_cache` attribute). They are read by `LegacyUpgradeOpExtension`
(`src/extension/src/ops/legacy_upgrade.hpp`), whose `create()` builds **one** canonical `ve1` node with the same output
count and order; a missing `scale` is synthesized as a `1/sqrt(E)` constant of the query element type:

| Legacy inputs | `write_to_cache` | Upgraded to |
|---|---|---|
| 4 / 5 (single source) | false | `ve1::BlockSparseAttention` |
| 6 / 7 with a floating-point input 6 (dual source) | false | `ve1::DualSourceBlockSparseAttention` |
| 7 with an `i32` / `i64` input 6 (`write_indices`), 8 | true | `ve1::BlockSparseAttentionWithCacheWrite` |

A 7-input node whose input 6 is neither floating point nor `i32` / `i64` is rejected, as is a `write_to_cache` value that
disagrees with the form the inputs describe. The new attributes are set explicitly by the upgrade, never required from
the old XML.

Serialization always writes `ve1`: the legacy version is read-only.

## GPU (providers `BlockSparseAttention@ve1`, `DualSourceBlockSparseAttention@ve1`, `BlockSparseAttentionWithCacheWrite@ve1`)

- CM kernels when the device has CM JIT support and systolic arrays, else the OpenCL C kernels of
  `src/gpu/ve1/kernels/ocl/` (see the GPU section of the [README](../../README.md)); f16 query/key/value;
  `block_size_q == block_size_kv` in {128, 256}; `Ev == E`; OpenCL: `E % 16 == 0` (`E % 32 == 0` with XMX).
- OpenCL prefill (`rtext_ocl_bsa_prefill.hpp`, shared by `prefill` and `prefill_multisource`): work-groups of 256
  queries, one query per work item, subgroups of 16 queries skip the KV blocks their query block masks. Per step of 16
  keys, online softmax in float with `exp2` (Q pre-scaled by `scale * log2(e)`), P rounded to half for P*V, as in CM.
  XMX: S = K * Q^T and O = P * V with DPAS, f16 K/V read with 2D block loads (V with the VNNI transform), an int8
  cache dequantized once per work-group into a double-buffered SLM chunk of 32 tokens. Without XMX every source is
  staged through SLM and accumulated with scalar FMAs.
- OpenCL decode: one subgroup per (batch, head, KV partition), then the same finalization as CM. Cache write: one
  work item per 8 channels (f16), one subgroup per token and head (int8 by token), one work item per channel and 16
  tokens of a group (int8 by channel).
- `block_mask` batch `Bm` is `1` (broadcast across `B`: the kernels index the mask with `b_mask = (Bm == 1 ? 0 : b)`) or
  `B`; the heads dimension must be dense (`Hm == Hq`), while the operation and the reference also accept
  `Hm` in `{1, Hkv}`. A node with a head-broadcast mask is valid in the model but is reported as unsupported by the GPU
  plugin (`query_model`), and compiling the model for the GPU throws. The same applies to the other device limits (f16
  only, block size 128 / 256, no causal dual source). FlashVSR feeds the `DraftBlockMask` output (batch 1).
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

`evaluate()` of `BlockSparseAttention` and `DualSourceBlockSparseAttention` implements the attention output for floating
point K/V. `BlockSparseAttentionWithCacheWrite::has_evaluate()` is false (`evaluate()` never writes the cache).
