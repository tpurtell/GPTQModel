# MC-FITQ: FITQ codes in the EXL3 / MC tensor layout

This is the exact storage and decode contract for the `fitq` codebook of the EXL3 quantizer
(`fitq_t2`, `fitq_t3`, `fitq_t4`, `fitq_t6`, `fitq_plain8`). It is normative for the quantizer in this repository and for any engine
that reads its output. The reference implementation is `gptqmodel/exllamav3/modules/quant/exl3_lib/fitq.py`
(`decode_tiles`, `reconstruct_rotated`); golden tiles are in `tests/data/fitq/mc_fitq_golden.json` (t4, t6, plain8)
and `tests/data/fitq/mc_fitq_syav_golden.json` (t2, t3). The codebook
is the `fitq` plugin of the EXL3 codebook registry (`exl3_lib/codebooks/fitq.py`).

FITQ is the code family of <https://github.com/Morrowmake/fitq> (Apache-2.0; spec `FORMAT.md`, CC BY 4.0). Only its
code math is used here: the value functions (`FORMAT.md` §6.2, §6.3), the value arithmetic (§6.7) and `plain8`
(§5.2).
FITQ's `.fitq` container, its row-major tile order and its large input Hadamard blocks are **not** used.

## 1. What stays the same as an MCG / MUL1 EXL3 tensor

For a linear `<name>` with `in` input features and `out` stored output features (`out` padded up to a multiple of
128, `in` a multiple of 128):

| tensor | dtype | shape | notes |
|---|---|---|---|
| `<name>.trellis` | int16 | `[in/16, out/16, 16*K]` | same shape, same tile order; `K` = 2 (`fitq_t2`), 3 (`fitq_t3`), 4 (`fitq_t4`), 6 (`fitq_t6`), 8 (`fitq_plain8`); a tile is `32*K` bytes |
| `<name>.suh` | fp16 | `[in]` | input signs, every value exactly `+1.0` or `-1.0` |
| `<name>.svh` | fp16 | `[out]` | output signs, `+1.0` or `-1.0`; exactly `0.0` for an all-zero (or padded) output channel |

- Tile `trellis[ti, tj]` covers input features `16*ti .. 16*ti+15` and output features `16*tj .. 16*tj+15`.
- File layout, shard layout, tensor names and the tile/shard reorder rules are unchanged: a reader that only
  moves tiles around needs no change.
- Rotation is unchanged: 128-block Sylvester Hadamard on both sides, signs in `suh` / `svh`. With `Wr` the decoded
  rotated matrix `[in, out]` (section 4):

      W[in, out] = diag(suh) * H128_blocks * Wr * H128_blocks * diag(svh)

  which is exactly `reconstruct_exl3_tensors` for MCG / MUL1, and is FITQ's `W = diag(s_out) had_out W~ had_in
  diag(s_in)` (`FORMAT.md` §7.2) with `rot_in = rot_out = 128`, transposed to our `[in, out]` orientation.
  There are no input-channel scales and no global scale folded into `suh`; there are no output-channel scales in
  `svh`. All magnitude lives in `fitq_srow` (section 2).

## 2. What is added

| tensor | dtype | shape | notes |
|---|---|---|---|
| `<name>.fitq` | int32 | `[]` (scalar) | codebook marker, the analogue of `.mcg` / `.mul1`. Value = `K`: `2` -> `fitq_t2`, `3` -> `fitq_t3`, `4` -> `fitq_t4`, `6` -> `fitq_t6`, `8` -> `fitq_plain8`. It must equal `trellis.shape[-1] / 16`. |
| `<name>.fitq_srow` | fp16 | `[out]` | FITQ `s_row`: one scale per output feature, **in the rotated basis** (it multiplies `Wr`, before the output Hadamard and `svh`). Finite and `> 0` for every entry. |

- A tensor carries exactly one of `.mcg`, `.mul1`, `.fitq` (none = 3INST).
- Config marker: the per-module `tensor_storage` entry carries
  `"codebook": "fitq_t2" | "fitq_t3" | "fitq_t4" | "fitq_t6" | "fitq_plain8"`,
  and the quantize config uses `codebook: "fitq"` (the code follows from the module's bit width).
- `fitq_srow` cannot be folded into `svh`: `svh` applies after the output Hadamard, `fitq_srow` before it.

## 3. Tile contents

A tile is read as little-endian u32 words `T[0 .. 8*K-1]`, the same view the MCG / MUL1 kernels use
(`T[w] = u16(trellis[.., 2w]) | u16(trellis[.., 2w+1]) << 16`; byte `b` of the tile is bits `8*(b%4) ..` of
`T[b/4]`).

### 3.1 Value order inside a tile (all codes)

A tile holds 256 values `q[p]`, `p = 0 .. 255`, in the **tensor-core order** MCG / MUL1 already use
(`tensor_core_perm`). Value `p` is the weight at input row `r` and output column `c` of the tile:

    b  = p >> 5          (0..7)
    a  = (p >> 3) & 3    (0..3)
    qq = (p >> 2) & 1
    nn = (p >> 1) & 1
    m  = p & 1
    r = 8*nn + 2*a + m       input feature  16*ti + r
    c = 8*qq + b             output feature 16*tj + c

So lane `l = p >> 3` (0..31) holds the 8 values `p = 8l .. 8l+7`, the same fragment a lane holds for MCG / MUL1.
A FITQ step `t` (4 values `p = 4t .. 4t+3`, `t = 0 .. 63`) is the four input rows `{2a, 2a+1, 2a+8, 2a+9}` of one
output column; lane `l` holds steps `2l` and `2l+1`.

### 3.2 `fitq_t4` (K = 4, 32 words) and `fitq_t6` (K = 6, 48 words)

The tile is one FITQ split-trellis stream (`FORMAT.md` §6.3) of 64 steps: 16 coarse words `C[0..15]` and
`W_f` fine words `F[..]` (`t4`: 16, `t6`: 32). FITQ stores `C` then `F`. **We store them interleaved per group of
four steps** (a whole-word permutation, nothing else changes):

    fitq_t4:   T[2j]   = C[j]      T[2j+1] = F[j]                             j = 0 .. 15
    fitq_t6:   T[3j]   = C[j]      T[3j+1] = F[2j]      T[3j+2] = F[2j+1]     j = 0 .. 15

Group `j` is steps `4j .. 4j+3` = values `p = 16j .. 16j+15` = lanes `2j` and `2j+1`. A group needs only its own
words plus the previous group's coarse word `C[(j-1) & 15]` (tail-biting: group 0 uses `C[15]`).

**Coarse state.** The coarse stream is `C[0], C[1], ...` read most significant bit first (stream bit `x` is bit
`31 - (x % 32)` of `C[x / 32]`), 8 bits per step, circular over 512 bits. Step `t` uses the 32-bit window ending
just before bit `8*(t+1)` (oldest bit most significant). With `j = t >> 2`, `i = t & 3`, `P = C[(j-1) & 15]`:

    i = 3:  x = C[j]
    i = 2:  x = (P << 24) | (C[j] >> 8)
    i = 1:  x = (P << 16) | (C[j] >> 16)
    i = 0:  x = (P <<  8) | (C[j] >> 24)

i.e. `x = low32( ((u64)P << 32 | C[j]) >> (8 * (3 - i)) )`. Equivalently, coarse byte `t` of the tile (the 8 bits
step `t` shifts in) is `(C[t >> 2] >> (8 * (3 - (t & 3)))) & 0xFF`, and `x_t` is bytes `t-3, t-2, t-1, t` (mod 64),
oldest in the top byte.

**Coarse value word** (all u32, wrapping; phase is `i = t & 3`):

    K0 = { 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 }
    K1 = { 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 }
    A = x * K0[i]
    B = x * K1[i]
    c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)      each byte 0 .. 45

**Fine word** (uncoded, planar, one byte lane per value):

    fitq_t4:  f = (F[j] >> (2*i)) & 0x03030303                    F[j] = T[2j+1]
    fitq_t6:  f = (F[2j + (i >> 1)] >> (4*(i & 1))) & 0x0F0F0F0F  F[2j + h] = T[3j+1+h]

**Value word and values:**

    fitq_t4:  r = c + 4*f          q range 0 .. 57     centre 28.5      unit = fp32 0x3DF62ACF (0.12019884)
    fitq_t6:  r = 4*c + 3*f        q range 0 .. 225    centre 112.5     unit = fp32 0x3D16A4F8 (0.03677842)
    q[4t + v] = (r >> (8*v)) & 0xFF        v = 0 .. 3

No byte lane carries into its neighbour. Every bit pattern of a tile is a legal stream.

Un-interleaving the words (`C` then `F`) gives exactly a FITQ `t4` / `t6` tile stream, and `q[0..255]` is then
exactly what FITQ's normative C decoder (`decode_tile`, `FORMAT.md` §6.6) returns for it. Only the meaning of
index `p` differs (section 3.1 instead of FITQ's row-major order).

### 3.3 `fitq_t2` (K = 2, 16 words) and `fitq_t3` (K = 3, 24 words): the SyAv codes

The tile is one FITQ `SyAv` stream (`FORMAT.md` §6.1, §6.2) of 64 steps, **stored as is**: `T[w]` is stream word
`w` (no interleave; a SyAv stream has no fine words). With `kS` = 8 (`t2`) or 12 (`t3`) bits per step, the stream
holds `B = 64 * kS` bits (512 / 768) in `W = 2 * kS` words, read most significant bit first (stream bit `x` is bit
`31 - (x % 32)` of `T[x / 32]`), circular over `B` bits.

**State.** Step `t` (values `p = 4t .. 4t+3`) uses the 32-bit window ending just before stream bit `kS*(t+1)`
(oldest bit most significant). With `a = kS*(t+1) - 32` (taken modulo `B`; `B` is a multiple of 32, so the wrap is
word-aligned), `w0 = a >> 5`, `o = a & 31`:

    x = low32( ((u64)T[w0] << 32 | T[(w0 + 1) % W]) >> (32 - o) )        (o = 0: x = T[w0])

    t2:  a = 8t - 24     (as the t4 / t6 coarse state: x = low32(((u64)T[j-1] << 32 | T[j]) >> 8*(3 - (t & 3))), j = t >> 2)
    t3:  a = 12t - 20

Lane `l` (values `8l .. 8l+7` = steps `2l`, `2l+1`) needs stream bits `kS*(2l+1) - 32 .. kS*(2l+2) - 1`
(`32 + kS` bits: 40 for `t2`, 44 for `t3`), inside at most two consecutive words for `t2` and three for `t3`
(cyclically). Equivalently, the `kS` bits step `t` shifts in are the low `kS` bits of `x_t`, at stream bits
`kS*t .. kS*t + kS - 1`.

**Value word** (all u32, wrapping; phase `t & 3`; the same table for `t2` and `t3`):

    K = { 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED }
    r1 = x * K[t & 3]
    r  = (r1 & 0x87878787) * 0x11 + r1
    q[4t + v] = (r >> (8*v)) & 0xFF        v = 0 .. 3            q range 0 .. 255

    centre = 32347 / 256 = 126.35546875 (both codes)
    fitq_t2:  unit = fp32 0x3C99E99B (0.01878815)
    fitq_t3:  unit = fp32 0x3CAB35F1 (0.02089974)

Every bit pattern of a tile is a legal stream, and an all-zero tile decodes to `q = 0` everywhere. `q[0..255]` of a
tile is exactly FITQ's normative C decoder (`decode_ring` / `decode_tile`, `FORMAT.md` §6.6) on the tile's words;
only the meaning of index `p` differs (section 3.1).

FITQ's third SyAv code, `t2p5` (`kS` = 10, 20 words = 40 int16 per tile, 2.5 bits per weight), has the same decode
with `a = 10t - 22` and `B = 640`, but no integer `K`: it is not a width of this format (the `fitq` marker and
`trellis.shape[-1] / 16` are integers). The quantizer's decoder and encoder take it (`SYAV_CODES["t2p5"]`); a
`t2p5` layout would need a non-integer width marker and a 40-int16 tile in every reader.

### 3.4 `fitq_plain8` (K = 8, 64 words = 256 bytes)

Byte `p` of the tile (little-endian: bits `8*(p%4) .. 8*(p%4)+7` of `T[p/4]`) is the unsigned byte `u[p]` of value
`p` (section 3.1 order). `q = u - 128`, so `q` is in `-128 .. 127`; the quantizer only writes `u` in `1 .. 255`.
Lane `l` holds bytes `8l .. 8l+7` = words `T[2l], T[2l+1]`. There is no trellis and no state.

## 4. Value arithmetic (rotated weight)

With `s = fp32(fitq_srow[16*tj + c])` (the fp16 value converted exactly), evaluated left to right in fp32, as in
`FORMAT.md` §6.7 / §5.2:

    fitq_t2 / t3 / t4 / t6:  Wr[16*ti + r, 16*tj + c] = fl32( fl32( fl32( fl32(q) - centre ) * unit ) * s )
    fitq_plain8:             Wr[16*ti + r, 16*tj + c] = fl32( s * fl32(u - 128) )

`fl32(q) - centre` is exact (a multiple of 1/256 of magnitude below 256; for t4 / t6 a half-integer, also exact
in fp16). The reference
reconstruction then applies section 1's rotation in fp32. An engine may fold `unit * s` (or `s`) into its own
per-output-feature scale after the GEMM and before the output Hadamard; that is a numerics choice of the engine,
not part of this format.

## 5. How the quantizer produces these (information)

- Rotation: `Wr = H128 * diag(suh) * W * diag(svh) * H128` with random signs (same seeds and sign streams as the
  MCG / MUL1 path). No GSS global scale and no channel-RMS scales.
- `fitq_srow` for `t2` / `t3` / `t4` / `t6`: `fp16(RMS over the input features of each output column of Wr)`, taken before any
  LDLQ feedback (FITQ `fit_group` rule); a value that rounds to 0 becomes `2^-14`.
- `fitq_srow` for `plain8`: `fp16(absmax / 127)` per output column of `Wr` (same floor), then FITQ's closed-form
  Hessian-weighted refit `s = fp16((q H w) / (q H q))` on the fixed codes, kept only where it does not raise the
  weighted error.
- Rounding for `t4` / `t6`: our block LDLQ (16 input features per block, last block first, the
  Hadamard-conjugated calibration Hessian with our `sigma_reg`), unchanged from MCG / MUL1. The tile encoder is
  FITQ's split-trellis beam Viterbi (vendored `pmsplit.cu`, Apache-2.0; `keep` = 1024 by default, tail-biting in
  two passes).
- Rounding for `t2` / `t3`: the same block LDLQ; the tile encoder is FITQ's SyAv beam Viterbi (the rule of FITQ's
  `pm_viterbi.cu`, run by the vendored `syav_fused.cu` on CUDA and by a torch implementation otherwise; `keep` =
  FITQ's default effort, 2048 for `t2` and 128 for `t3`), tail-biting in two passes: pass 1 on the tile rolled by
  32 steps from a free start, pass 2 from and to the group pass 1 enters rolled step 32 in.
- Rounding for `plain8`: FITQ's rule, `u = clamp(round(w / s) + 128, 1, 255)` with GPTQ feedback one input
  feature at a time through the Cholesky factor of the inverse of the same Hessian, run from the last input
  feature to the first (the direction of our block LDLQ).
- Codes are fixed: no codebook parameter is fitted or stored. `unit` and `centre` are the constants above.

### SyAv CUDA beam dispatch

The default beams need different amounts of shared memory and expansion strategies. For `t2` at `keep = 2048`
(`dispatch_t2_fast` -> `syav_t2_fast_kern<1664, 4480, 320, 8, 3>`), a 320-thread block packs `{bG, bM}` into `uint2`
(`bGM[2048]`), overlays SMEM (`LayT2Fast`, 32,608 B <= 32,768 B; `REG:64`, `LOCAL:0`) so three blocks stay resident
per SM on 99 KB SMEM devices, and splits survivor evaluation and deduplication into zero-ring phases:

- `prepare_t2_fast` (`fitq_syav.cu:3243`): skips mate-ring construction on the hot path and overlaps `ro`/`ro_sc`/`e0s`
  scatter (warps 0..1) with an 8-warp 16-tap tree 32-bin histogram convolution (warps 2..9, `bar.sync 2, 256`).
- `eval_hits_t2_fast` (`fitq_syav.cu:4118`) + `flush_err4m_2x_t2_fast` (`fitq_syav.cu:4046`): runs an unrolled 64-symbol
  ping-pong `__dp4a` scan (`t2_dp4a_neg_thr` folded negated threshold, opaque `t2_syav_word_std`, `NSP = 8`), drains
  64-bit survivor masks via branchless `cur & (cur - 1u)` into a linear per-warp queue (`qlow[NW * 96]`), and calls
  64-item 2x-ILP exact FP32 scoring (`flush_err4m_2x_t2_fast`) into 16 L2-resident hash partitions (`P_CAP = 2048`),
  summarizing partition counts and exclusive prefix sums (`p_pref[17]`) via a warp-0 shuffle scan.
- `dedup_smem_t2_fast` (`fitq_syav.cu:3520`): greedily packs the 16 partitions into batches of `<= M_MAX = 640` items
  using an O(1) `__ballot_sync`/`__clz` lookup on `p_pref`, resolves partition cutoffs uniformly while overlapping
  `clear_ht`, and deduplicates in a 32-bit native-atomic SMEM open-addressed table (`ht_u[1664]` + `ht_uc[1664]`) with
  interleaved `bGM` loads, interleaved `ht_uc`/winner-claim CAS, and in-place exact FP32 tie-break fixup (`tie_tmp`),
  writing up to `BUF_UNIQ = 4480` unique survivors into `buf_uniq`.
- Rare high-`rho` fallbacks: if any partition exceeds `M_MAX = 640` (`F->p_large`), `dedup_large_step_t2_fast`
  (`fitq_syav.cu:3720`) processes partitions in 1 pass or 2 hash sub-splits; if any partition overflows `P_CAP = 2048`
  (`F->p_ovf`), `eval_and_dedup_ring_t2_fast` (`fitq_syav.cu:3873`) builds an exact cyclic mate ring inside the 12,288 B
  SMEM overlay and handles the remainder of that step without triggering host/device tile retries.
- `select_beam_t2_fast` (`fitq_syav.cu:4437`): selects bin-sorted exact top-K survivors via a 512-bin parallel
  histogram (`t2_parallel_scan_hist512`) and warp bitonic edge cutoff (`warp_bitonic_sort32`/`warp_bitonic_sort64`).

A `t3` block at `keep = 128` keeps only the 128 parents it needs, leaving room for more independent tiles per SM.

| Path in `gptqmodel_ext/exllamav3/quant/fitq_syav.cu` | Prior (`ed6f4d04c` / `cd65c825b`) | Current `dispatch_ks` (`fitq_syav.cu:5404–5482`) |
| --- | --- | --- |
| `t2`, `keep = 2048` (states-only) | `ed6f4d04c:3073–3079`: 5120 hit slots at 1 block/SM (`NT=1024`) in `syav_fused_kern`. `cd65c825b:4936–4939`: `dispatch_t2_fast<5120, 320, 1488, 24, 3>` with inline mate-ring dedup (`rhead[1488]`), 2-warp `conv32`, and 32-item flush. | `fitq_syav.cu:5467–5472`: dispatches `dispatch_t2_fast<1664, 4480, 320, 8, 3>` -> `syav_t2_fast_kern` (32,608 B SMEM, 3 blocks/SM on SM121, `REG:64`, `LOCAL:0`, 0 spills in hot helpers) with zero-ring 8-warp `conv32`, unrolled 64-symbol `__dp4a` scan + 64-item 2x-ILP flush, O(1) `p_pref` SMEM Supernova dedup (`HT_N = 1664`), and cold large-step / mate-ring fallbacks whenever `LayT2Fast::total <= di.max_smem`; otherwise falls back to `syav_fused_kern`. |
| `t3`, `keep = 128` (`B > sm_count`) | `ed6f4d04c:3012–3013`: 128 parent slots, 512 hit slots (`NT=256`, 4 blocks/SM). | Unchanged (`fitq_syav.cu:5410–5411`). |

```mermaid
flowchart TD
    A["fitq_syav_encode_tiles"] --> B{"dispatch_ks"}
    B -->|"t2 keep=2048, states-only, LayT2Fast fits SMEM"| C["dispatch_t2_fast -> syav_t2_fast_kern (320 thr, 3 blk/SM)"]
    B -->|"t3 keep=128 and B > SM count"| D["128 parent slots (syav_fused_kern)"]
    B -->|"other configurations or fallback"| E["General launch sizes (syav_fused_kern)"]
    C --> P["prepare_t2_fast (zero-ring, 8-warp 16-tap conv32)"]
    P --> EV["eval_hits_t2_fast (unrolled 64-sym dp4a + flush_err4m_2x_t2_fast)"]
    EV -->|"normal (p_ovf=0, p_large=0)"| DD["dedup_smem_t2_fast (16-part O(1) p_pref, HT_N=1664)"]
    EV -->|"partition > 640 (p_large=1)"| DL["dedup_large_step_t2_fast"]
    EV -->|"partition > 2048 (p_ovf=1)"| DR["eval_and_dedup_ring_t2_fast (cold mate-ring overlay)"]
    DD --> SB["select_beam_t2_fast (512-bin hist + bitonic cutoff)"]
    DL --> SB
    DR --> SB
    SB --> F{"Per-tile finite, X_LIMIT, and search checks"}
    D --> G{"encode_one_tile"}
    E --> G
    F -->|"success"| H["Return states"]
    G -->|"success"| H
    F -->|"|x| > X_LIMIT or search unsettled"| I["syav_retry_kern (exact 256-bin radix)"]
    G -->|"|x| > X_LIMIT or search unsettled"| I
    I -->|"success"| H
    F -->|"nonfinite input"| J["Nonzero tile status (-999999)"]
    G -->|"nonfinite input"| J
    I -->|"failure"| J
    J --> K["_encode_syav raises RuntimeError"]
    classDef failure fill:#fee,stroke:#900,color:#500
    class J,K failure
```

Matched 16-expert `encode_many` benchmark (`NVIDIA GB10`, SM121, `NVIDIA_TF32_OVERRIDE=0`, `clocks_event_reasons=0x0`,
median of 3 reps after 1 warm-up; 60/60 packed SHA-256 exact match vs `cd65c825b` and 20/20 vs `ed6f4d04c`):

| Variant | `t2` tile encode (s) | `t2` gate+up (s) | `t2` down (s) | `t2` vs `ed6f4d04c` | `t3` tile encode (s) |
| --- | --- | --- | --- | --- | --- |
| `ed6f4d04c` (`syav_fused_kern`) | 28.251 | 19.006 | 9.245 | 1.000x | 6.940 |
| `cd65c825b` (mate-ring `syav_t2_fast_kern`) | 11.193 | 7.593 | 3.602 | 2.524x | 6.895 |
| Current (zero-ring Supernova `syav_t2_fast_kern`) | 9.753 | 6.593 | 3.157 | 2.897x | 6.903 |

Every path uses the identical FP32 FMA error chain (`err4m`/`err3m`), successor tie-break order (`cost`, parent `M`,
parent `g`), and exact top-K cutoff; any tile exceeding `X_LIMIT` or failing to settle falls back on-stream to
`syav_retry_kern`. The tile layout and row scales stay unchanged.

## 6. Size

Per weight: exactly `K` bits in `trellis`, plus 16 bits per output feature for `fitq_srow` (and the unchanged
`suh` / `svh`). A `fitq_t4` tensor is the same size as a K4 MCG / MUL1 tensor plus `2 * out` bytes.
