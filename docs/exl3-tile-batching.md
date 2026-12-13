<!-- SPDX-License-Identifier: Apache-2.0 -->

# EXL3 tile batching and addressing

EXL3 can encode independent tiles together. LDLQ still needs the error from later rows before it can encode earlier rows. Its batch dimension therefore spans projections. Without feedback, the batch can span whole rows of tiles.

```mermaid
flowchart TD
  A["fallback_quant"] --> B["tile_core_permute on whole tile rows"]
  B --> C["quantize_tiles_multigpu"]
  C -->|one device| D["quantize_tiles"]
  C -->|multiple devices| P{"tiles on first GPU?"}
  P -->|no| Q["ValueError"]
  P -->|yes| E["encode_tiles on the first GPU's slice"]
  P -->|yes, nonempty remote suffix| F["get_pinned in _pinned_tls and record ready"]
  F --> G["remote streams wait, encode_tiles and copy results back"]
  E --> H["main stream joins remote streams and gathers suffix"]
  G -->|success| H
  G -->|failure| R["main_stream.wait_stream before propagating error"]
  classDef error fill:#ffd6d6,color:#222
  class Q,R error
  D --> I["tile_core_permute_i and store codes"]
  H --> I
  J["ldlq_many / _ldlq_syav_many / _ldlq_split_batch"] --> K["stack current span and diagonal factors"]
  K --> L["torch.baddbmm for in-span feedback when present"]
  L --> M["encode one 16-row step across matrices"]
  M -->|earlier rows in span| L
  M -->|earlier spans| N["per-matrix addmm_ into product cache"]
  N --> K
  M -->|split batch complete| O["clone each packed trellis for independent storage"]
```

```mermaid
flowchart LR
  A["blockwise_preapply_had_l_ / blockwise_preapply_had_r_"] --> B["batched matmul"]
  B -->|success| C["copy into original view"]
  B -->|out of memory| D["transform one block at a time"]
  E["block_trace"] --> F["full product and FP64 sum"]
  F -->|out of memory| G["sum streamed einsum partials"]
  H["pack_trellis / unpack_trellis / reconstruct"] --> I{"valid K, tensors and grid extent?"}
  I -->|no| J["TORCH_CHECK error before dispatch"]
  I -->|yes, empty| K["return"]
  I -->|yes, nonempty| L["flat grid and size_t offsets"]
  classDef fallback fill:#fff1cc,color:#222
  classDef error fill:#ffd6d6,color:#222
  class D,G fallback
  class J error
```

| Source at a7a3dd467931 | Previous behavior | Current behavior |
|---|---|---|
| `quantize.py:317–396` | All tiles round-tripped through host memory | Only remote slices use thread-local staging |
| `quantize.py:450–476,1651–1668` | One product per Hadamard block or Hessian column group | One product per operation when memory permits. FP64 trace accumulation can change the last bits |
| `quantize.py:802–816`, `fitq.py:909–928,1063–1081` | Per-projection feedback at every step | Batched in-span feedback, with one cross-span update per projection |
| `quantize.py:883–922` | One tile row per encode call | Target 4096 tiles per call, at least one row. The encoder still limits scratch independently |
| `pack.cu:22,85,113,172`, `reconstruct.cu:25–32,84,116–128` | Two-dimensional grids and 32-bit offset arithmetic | One block per tile for pack and unpack, one per eight adjacent tiles for reconstruction |

The native entry points accept K from 1 through 8. Trellis buffers are contiguous int16 tensors on one GPU with four-byte alignment. Reconstruction reads eight-tile groups and writes contiguous FP16 output, with both buffers aligned to 16 bytes. The flat grid must fit a signed 32-bit block count. Storage formats and codebook selection are unchanged.
