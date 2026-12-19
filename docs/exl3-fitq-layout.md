# MC-FITQ: FITQ codes in the EXL3 / MC tensor layout

This is the exact storage and decode contract for the FITQ codes of the EXL3 quantizer (`fitq_fq2`, `fitq_q3k2p5`,
`fitq_fq3`, `fitq_q2k3p5`, `fitq_t4`, `fitq_q3k4p5`, `fitq_q3k5`, `fitq_q3k5p5`, `fitq_q4k6`, `fitq_plain8`). It is normative
for the quantizer in this repository and for any engine that reads its output. The reference implementation is
`gptqmodel/exllamav3/modules/quant/exl3_lib/fitq.py` (`decode_tiles`, `reconstruct_rotated`; the codes of sections 3.6
and 3.7 in `fitq_stream.py`); golden tiles are in `tests/data/fitq/mc_fitq_golden.json` (t4, plain8),
`tests/data/fitq/mc_fitq_q4k6_golden.json` (q4k6) and `tests/data/fitq/mc_<code>_golden.json` (sections 3.6 and 3.7).

One codebook of the EXL3 codebook registry, `fitq` (`exl3_lib/codebooks/fitq.py`), reads and writes these tensors:

- It writes **FITQp**: `fitq_fq2` at 2 bits, `fitq_q3k2p5` at 2.5, `fitq_fq3` at 3, `fitq_q2k3p5` at 3.5, `fitq_t4` at 4,
  `fitq_q3k4p5` at 4.5, `fitq_q3k5` at 5, `fitq_q3k5p5` at 5.5, `fitq_q4k6` at 6 and `fitq_plain8` at 8; `suh` holds the
  input signs alone (section 5).
- It reads each of them by its marker (section 2.1).
- These are FITQ 2.0's codes (`FORMAT_2_DEV.md` section 2), and every unit is FITQ 2.0's canonical default unit for
  that code. A reader takes the unit from the marker.

FITQ is the code family of <https://github.com/Morrowmake/fitq> (Apache-2.0; spec `FORMAT.md`, CC BY 4.0, and the
FITQ 2.0-dev draft `FORMAT_2_DEV.md`). Only its code math is used here: the value functions (`FORMAT.md` §6.3), the
value arithmetic (§6.7), `plain8` (§5.2) and the FITQ 2.0 codes and units (`FORMAT_2_DEV.md` section 2). The
definitions of `fitq_q4k6` (its value function, `3*c + 4*f`, centre and unit), `fitq_q2k3p5` (its 24-bit window with
6 coarse bits per step, value function, `c + 4*f`, centre and unit) and the codes of section 3.7 are FITQ's too, under
the same license.
FITQ's `.fitq` container, its row-major tile order and its large input Hadamard blocks are **not** used.

## 1. What stays the same as an MCG / MUL1 EXL3 tensor

For a linear `<name>` with `in` input features and `out` stored output features (`out` padded up to a multiple of
128, `in` a multiple of 128):

| tensor | dtype | shape | notes |
|---|---|---|---|
| `<name>.trellis` | int16 | `[in/16, out/16, 16*K]` | same shape, same tile order; `K` is the code's rate (section 2.1); a tile is `32*K` bytes (`fitq_q3k2p5`: 40 int16 = 80 bytes; `fitq_q2k3p5`: 56 int16 = 112 bytes) |
| `<name>.suh` | fp16 | `[in/R_in, R_in]` | input signs, `+1.0` or `-1.0`: FITQ stores no per-channel input scales; the row length is the input rotation block `R_in` |
| `<name>.svh` | fp16 | `[out/R_out, R_out]` | output signs, `+1.0` or `-1.0`; exactly `0.0` for an all-zero (or padded) output channel; the row length is the output rotation block `R_out` |

- Tile `trellis[ti, tj]` covers input features `16*ti .. 16*ti+15` and output features `16*tj .. 16*tj+15`.
- File layout, shard layout, tensor names and the tile/shard reorder rules are unchanged: a reader that only
  moves tiles around needs no change.
- Rotation (#843): each matrix states its Sylvester Hadamard block widths `R_in` and `R_out`, powers of two of at
  least 128 that divide `in` and `out`. The sign records carry them as their row length, and the tensor-storage
  entry states them as `"rotation": {"input": R_in, "output": R_out}`; a loader refuses an entry without it, or one
  that disagrees with the sign records. No width is implied. With `Wr` the decoded rotated matrix `[in, out]`
  (section 4):

      W[in, out] = diag(suh) * H_Rin_blocks * Wr * H_Rout_blocks * diag(svh)

  which is FITQ's `W = diag(s_out) had_out W~ had_in diag(s_in)` (`FORMAT.md` §7.2) with `rot_in = R_in`,
  `rot_out = R_out`, transposed to our `[in, out]` orientation. `H_R = H_(R/128) ⊗ H_128`, so an `R`-wide block is
  the `H128` rotation of each 128 slice followed by an `R/128`-point mix across the slices (each scaled by
  `1/sqrt`); at `R = 128` it is exactly `reconstruct_exl3_tensors` of MCG / MUL1, which keep flat sign records and
  imply 128 x 128. Where an engine splits a matrix input across GPUs the encoder keeps that input at 128. The INT8
  activation path keeps its 128-wide blocks after the rotation.
  `suh` and `svh` are pure signs: there is no global scale folded into `suh`, no per-channel input scale in it and no
  output-channel scale in `svh`; the per-output magnitude lives in `fitq_srow` (section 2). A loader refuses a `suh`
  that is not exactly +-1.

## 2. What is added

| tensor | dtype | shape | notes |
|---|---|---|---|
| `<name>.fitq` | int32 | `[]` (scalar) | codebook marker, the analogue of `.mcg` / `.mul1`. Value = the **code id** (section 2.1). `trellis.shape[-1]` must equal `16*K` of that code. |
| `<name>.fitq_srow` | fp32 | `[out]` | FITQ `s_row`: one scale per output feature, **in the rotated basis** (it multiplies `Wr`, before the output Hadamard and `svh`). IEEE-754 FP32, a finite normal value `>= 2^-126` for every entry: FITQ 2.0 stores every linear matrix's `s_row` in FP32 (`FORMAT_2_DEV.md` §1.2 rule 9), and every encode writes it so. Readers also take fp16 `[out]`, finite and `> 0`: the packages encoded before FITQ 2.0 (CuteAFD `fitq_format` 2), which decode with that value converted exactly to fp32. |

- A tensor carries exactly one of `.mcg`, `.mul1`, `.fitq` (none = 3INST).
- Config marker: the per-module `tensor_storage` entry carries `"codebook":` the code name (`"fitq_fq2"`,
  `"fitq_t4"`, ...), and the quantize config uses `codebook: "fitq"` (the FITQp code follows from the
  module's bit width, `bits` 2.5 for `fitq_q3k2p5`, 3.5 for `fitq_q2k3p5`; the width is never truncated to an integer).
- `fitq_srow` cannot be folded into `svh`: `svh` applies after the output Hadamard, `fitq_srow` before it.

### 2.1 Code ids and non-integer widths

`K` is the code's rate in bits per weight. Every code has its own tile width `16*K` int16, and the `fitq` marker is
its **code id**:

| code | FITQ 2.0 name | `K` | `kS` | tile int16 (`16*K`) | u32 words | code id (`fitq` value) |
|---|---|---|---|---|---|---|
| `fitq_fq2` | fq2 | 2 | 8 | 32 | 16 | 2020 |
| `fitq_q3k2p5` | fq2p5 | 2.5 | 10 | 40 | 20 | 10325 |
| `fitq_fq3` | fq3 | 3 | 8 | 48 | 24 | 2030 |
| `fitq_q2k3p5` | fq3p5 | 3.5 | 6 | 56 | 28 | 10235 |
| `fitq_t4` | fq4 | 4 | - | 64 | 32 | 4 |
| `fitq_q3k4p5` | fq4p5 | 4.5 | 10 | 72 | 36 | 10345 |
| `fitq_q3k5` | fq5 | 5 | 8 | 80 | 40 | 1035 |
| `fitq_q3k5p5` | fq5p5 | 5.5 | 6 | 88 | 44 | 10355 |
| `fitq_q4k6` | fq6 | 6 | - | 96 | 48 | 1046 |
| `fitq_plain8` | plain8 | 8 | - | 128 | 64 | 8 |

- `fitq_t4` and `fitq_plain8` have the code id `K`. `fitq_fq2` and `fitq_fq3` have `2000 + 10*K`. The other ids are
  `1000 + 10*v + K` for value function Qv (sections 3.2, 3.6 and 3.7); a half width writes the digits of `K` without
  the point: `fitq_q2k3p5` is 10 2 35, so 10235. No two codes share an id.
- Each tile width belongs to one code, but a reader maps the marker to the code with this table and checks
  `trellis.shape[-1] == 16*K`; it must never derive the code from the width. Metadata without a materialized marker
  names the code by its `tensor_storage` code name.
- Metadata carries the rate as a number: a `fitq_q3k2p5` module's `tensor_storage` entry has `"codebook":
  "fitq_q3k2p5"` and `bits` 2.5, and a checkpoint whose routed experts are `fitq_q3k2p5` declares `bits` 2.5.
- An engine that keys widths by an integer (decoder tiers, kernel tables, package names) uses the code id; tile
  bytes always come from the tile width (`32*K`: 80 bytes for `fitq_q3k2p5`), never from `32 * code id`.

How `validate_fitq_tensors` resolves the code (every loader and reconstruction path calls it first):

```mermaid
flowchart TD
    A["tensors: trellis, suh, svh, fitq, fitq_srow<br/>declared = tensor_storage code name or None"] --> B{"exactly the fitq marker?"}
    B -- no --> X["refuse"]
    B -- yes --> C{"fitq marker materialized?"}
    C -- yes --> D{"marker value in CODES_BY_ID?"}
    D -- no --> X
    D -- yes --> E{"declared is None or equals the marker's code?"}
    E -- no --> X
    E -- yes --> F{"trellis width == code tile width?"}
    F -- no --> X
    C -- "no (meta, metadata only)" --> G{"exactly one code with this width<br/>and the declared name?"}
    G -- no --> X
    G -- yes --> H["code"]
    F -- yes --> H
    H --> I{"dims 128-aligned; suh fp16 [in] of +-1;<br/>svh fp16 [out] of +-1 / 0; fitq_srow fp32 [out] finite normal > 0<br/>(or fp16 [out] finite > 0)?"}
    I -- no --> X
    I -- yes --> J["return the code"]
```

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

### 3.2 `fitq_t4` (K = 4, 32 words) and `fitq_q4k6` (K = 6, 48 words)

The tile is one FITQ split-trellis stream (`FORMAT.md` §6.3) of 64 steps: 16 coarse words `C[0..15]` and
`W_f` fine words `F[..]` (`t4`: 16, `q4k6`: 32). FITQ stores `C` then `F`. **We store them interleaved per group of
four steps** (a whole-word permutation, nothing else changes):

    fitq_t4:   T[2j]   = C[j]      T[2j+1] = F[j]                             j = 0 .. 15
    fitq_q4k6: T[3j]   = C[j]      T[3j+1] = F[2j]      T[3j+2] = F[2j+1]     j = 0 .. 15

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
    t4 (Q3):      c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)      each byte 0 .. 45
    q4k6 (Q4):    c = the same + ((B >> 4) & 0x0F0F0F0F)                                 each byte 0 .. 60

**Fine word** (uncoded, planar, one byte lane per value):

    fitq_t4:   f = (F[j] >> (2*i)) & 0x03030303                    F[j] = T[2j+1]
    fitq_q4k6: f = (F[2j + (i >> 1)] >> (4*(i & 1))) & 0x0F0F0F0F  F[2j + h] = T[3j+1+h]

**Value word and values:**

    fitq_t4:  r = c + 4*f          q range 0 .. 57     centre 28.5      unit = fp32 0x3DF62ACF (0.12019884)
    fitq_q4k6: r = 3*c + 4*f       q range 0 .. 240    centre 120       unit = fp32 0x3D116618 (0.03549775)
    q[4t + v] = (r >> (8*v)) & 0xFF        v = 0 .. 3

No byte lane carries into its neighbour. Every bit pattern of a tile is a legal stream.

Un-interleaving the words (`C` then `F`) gives exactly a FITQ `t4` tile stream (for `q4k6` the same stream with 32
fine words and the Q4 value function), and `q[0..255]` is then exactly what FITQ's normative C decoder (`decode_tile`,
`FORMAT.md` §6.6) returns for it. Only the meaning of index `p` differs (section 3.1 instead of FITQ's row-major order).

### 3.4 `fitq_plain8` (K = 8, 64 words = 256 bytes)

Byte `p` of the tile (little-endian: bits `8*(p%4) .. 8*(p%4)+7` of `T[p/4]`) is the unsigned byte `u[p]` of value
`p` (section 3.1 order). `q = u - 128`, so `q` is in `-128 .. 127`; the quantizer only writes `u` in `1 .. 255`.
Lane `l` holds bytes `8l .. 8l+7` = words `T[2l], T[2l+1]`. There is no trellis and no state.

### 3.6 `fitq_q2k3p5` (K = 3.5, 28 words)

A split-trellis code with a shorter window and fewer coarse bits than the codes of section 3.2: every step of 4 values
takes **6** new bits of a tail-biting coarse stream and looks at the last **24**; every value adds 2 uncoded fine bits. The
tile is the stream as it is, not interleaved:

    T[0 .. 11]  = C[0 .. 11]     coarse words (64 steps * 6 bits = 384 bits)
    T[12 .. 27] = F[0 .. 15]     fine words (4 steps per word)

Step `t` (`t = 0 .. 63`) decodes the values `p = 4t + v`, `v = 0 .. 3`, whose place in the tile is section 3.1.

**Coarse state.** The coarse stream is `C[0], C[1], ...` read most significant bit first: stream bit `x` is bit
`31 - (x % 32)` of `C[x / 32]`, `x = 0 .. 383`. It is a ring: bit `x` with `x < 0` is bit `x + 384`. The state `x_t` of
step `t` is the 24 stream bits `6t - 18 .. 6t + 5`, the oldest (lowest stream position) most significant:

    x_t = sum over k = 0 .. 23 of  bit((6t - 18 + k) mod 384) << (23 - k)          0 <= x_t < 2^24

The 6 bits that step `t` adds are the low 6 bits of `x_t`, at stream bits `6t .. 6t + 5`. Steps 0, 1 and 2 reach back over
the end of the ring (18, 12 and 6 bits); nothing else is stored for the closing. With `e = 6 (t + 1)`, `w = (e - 1) >> 5`
and `P = C[w - 1]` (`C[11]` for `w = 0`):

    x_t = ( ((u64)P << 32 | C[w]) >> (32 (w + 1) - e) ) & 0xFFFFFF                 the shift is 0 .. 30

**Coarse value word** (u32, wrapping; only `K0`, no second multiplier):

    K0 = { 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 }
    A = x_t * K0[t & 3]
    c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)                                 each byte 0 .. 30

**Fine word** (uncoded; byte `v` belongs to value `v` of the step):

    f = (F[t >> 2] >> (2 * (t & 3))) & 0x03030303                                  each byte 0 .. 3

**Value word and values:**

    r = c + 4 * f                                                                  each byte 0 .. 42, no carry between bytes
    q[4t + v] = (r >> (8 * v)) & 0xFF
    centre = 21        unit = fp32 0x3E14F4B8 (0.14546478)

Value arithmetic, row scale, rotation and signs are those of every trellis code (sections 4 and 1). Every bit pattern of a
tile is a legal stream, and an all-zero tile decodes to `q = 0` everywhere.

### 3.7 `fitq_fq2`, `fitq_q3k2p5`, `fitq_fq3`, `fitq_q3k4p5`, `fitq_q3k5`, `fitq_q3k5p5` (K = 2, 2.5, 3, 4.5, 5, 5.5)

These codes have the tile of section 3.6, the stream as it is, with other sizes: the coarse words, then the fine words.

| code | window `L` | new bits per step `kS` | fine bits | coarse words `2 kS` | fine words | `q` | `centre` | `unit` (fp32) |
|---|---|---|---|---|---|---|---|---|
| `fitq_fq2` | 32 | 8 | 0 | 16 | 0 | `c` (Q3, 0 .. 45) | 22.5 | 0x3E004030 |
| `fitq_q3k2p5` | 32 | 10 | 0 | 20 | 0 | `c` (0 .. 45) | 22.5 | 0x3E05617A |
| `fitq_fq3` | 32 | 8 | 1 | 16 | 8 | `c + 8 f` (Q2 coarse, 0 .. 38) | 19 | 0x3E18A01C |
| `fitq_q3k4p5` | 32 | 10 | 2 | 20 | 16 | `c + 4 f` (0 .. 57) | 28.5 | 0x3DFCE181 |
| `fitq_q3k5` | 32 | 8 | 3 | 16 | 24 | `4 c + 7 f` (0 .. 229) | 114.5 | 0x3D073D59 |
| `fitq_q3k5p5` | 24 | 6 | 4 | 12 | 32 | `3 c + 4 f` (0 .. 195) | 97.5 | 0x3D1DDC2B |

**Coarse state.** With the stream bits of section 3.6 on a ring of `64 kS` bits, the state of step `t` is the `L` bits that end
before stream bit `kS (t + 1)`, the oldest most significant:

    x_t = sum over k = 0 .. L-1 of  bit((kS (t + 1) - L + k) mod 64 kS) << (L - 1 - k)

With `e = kS (t + 1)`, `w = (e - 1) >> 5` and `P = C[w - 1]` (the last coarse word for `w = 0`):

    x_t = ( ((u64)P << 32 | C[w]) >> (32 (w + 1) - e) ) & (2^L - 1)

**Coarse value word** (u32, wrapping), with `K0` of section 3.6 and `K1 = { 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 }`:

    A = x_t * K0[t & 3]        B = x_t * K1[t & 3]
    Q3 (every code but fitq_fq3):  c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)   each byte 0 .. 45
    Q2 (fitq_fq3):                 c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)                      each byte 0 .. 30

**Fine word** of step `t`; byte `v` belongs to value `v`:

    1 fine bit:   f = (F[t >> 3] >> (t & 7)) & 0x01010101          (8 steps per word)
    2 fine bits:  f = (F[t >> 2] >> (2 (t & 3))) & 0x03030303
    4 fine bits:  f = (F[t >> 1] >> (4 (t & 1))) & 0x0F0F0F0F
    3 fine bits:  8 steps in 3 words. With g = t >> 3, i = t & 7 and U = F[3g .. 3g + 2]:
        i < 6:   f = (U[i >> 1] >> (3 (i & 1))) & 0x07070707
        i = 6:   f = ((U[0] >> 6) & 0x03030303) | ((U[1] >> 4) & 0x04040404)
        i = 7:   f = ((U[1] >> 7) & 0x01010101) | ((U[2] >> 5) & 0x06060606)

The value word `r = sc * c + delta * f` (the column `q`) has no carry between bytes, and `q[4t + v] = (r >> (8 v)) & 0xFF`.

## 4. Value arithmetic (rotated weight)

With `s = fp32(fitq_srow[16*tj + c])` (FP32 as stored; an fp16 scale converted exactly), evaluated left to right in fp32, as in `FORMAT_2_DEV.md` §1.3 and §2
(`FORMAT.md` §6.7 / §5.2):

    every code but plain8:  Wr[16*ti + r, 16*tj + c] = fl32( fl32( fl32( fl32(q) - centre ) * unit ) * s )
    fitq_plain8:             Wr[16*ti + r, 16*tj + c] = fl32( s * fl32(u - 128) )

`fl32(q) - centre` is exact (a multiple of 1/256 of magnitude below 256; for the codes of sections 3.2, 3.6 and 3.7 an integer or a
half-integer, also exact in fp16). The reference
reconstruction then applies section 1's rotation in fp32. An engine may fold `unit * s` (or `s`) into its own
per-output-feature scale after the GEMM and before the output Hadamard; that is a numerics choice of the engine,
not part of this format.

## 5. How the quantizer produces these (information)

- Rotation: `Wr = H128 * diag(suh)^-1 * W * diag(svh) * H128` with random signs (same seeds and sign streams as the
  MCG / MUL1 path). No GSS global scale.
- `suh` holds the input signs alone, as in FITQ 1.0 and the 2.0 draft (no `s_in`). Every matrix of one input width
  stores the same `suh` (one seed), so a layer's routed experts share their rotation.
- `fitq_srow` for every trellis code: `fp32(sqrt(mean(w^2)))` over the input features of each output column of `Wr`,
  the sum taken in FP64 and rounded once to FP32 (FITQ 2.0 `trellis._row_rms_fp64`), before any LDLQ feedback (FITQ
  `fit_group` rule); a value below the smallest normal FP32 (`2^-126`, an all-zero output) becomes `2^-14`. After the
  LDLQ every trellis code gets FITQ 2.0's closed-form refit on the fixed codes (`refit_row_scales`): the factor
  `(q H w) / (q H q)` is evaluated in FP64, limited to 0.8 to 1.25 (a guard that rarely acts), the new scale
  `fp32(s * factor)` must be a finite normal FP32, and a column takes it only where it lowers the weighted error.
- `fitq_srow` for `plain8`: `fp32(absmax / 127)` per output column of `Wr` (same floor), then FITQ 2.0's closed-form
  Hessian-weighted refit on the fixed codes, in FITQ 2.0's FP32 steps (`Plain8Quantizer` with FP32 scales):
  `raw = fp32((q H w) / (q H q))` (sums in FP64), `s' = fl32(s * clamp(fl32(raw / max(s, 1e-30)), 0.8, 1.25))` (two
  FP32 roundings, unlike the trellis refit's one; below 1e-30 the ratio is taken against 1e-30, as in FITQ 2.0), kept
  only where `s'` is a finite normal FP32 and does not raise the weighted error. A non-positive `q H w` or `q H q`
  keeps `s`.
- Rounding for `t4` / `q4k6`: our block LDLQ (16 input features per block, last block first, the
  Hadamard-conjugated calibration Hessian with our `sigma_reg`), unchanged from MCG / MUL1. The tile encoder is
  FITQ's split-trellis beam Viterbi (vendored `pmsplit.cu`, Apache-2.0; `keep` = 1024 by default, tail-biting in
  two passes).
- Rounding for `fq2` / `fq3` / `q3k5`: the same block LDLQ; the tile encoder is the split-trellis beam Viterbi with
  the code's value function (`fitq_split_beam.cu`; `keep` = 1024 by default, tail-biting in two passes).
- Rounding for `q2k3p5`: the same block LDLQ; the tile encoder is FITQ's fused beam Viterbi for this code
  (`fitq_q2_l24.cu`; `keep` = 1024 by default, tail-biting in two passes), with the torch reference search in `fitq_stream.py`.
- Rounding for `q3k2p5` / `q3k4p5` / `q3k5p5`: the same block LDLQ; the tile encoder is FITQ's fused encoder of the codes with 4
  values per step (`fitq_v4.cu`; `keep` = 1024 by default, tail-biting in two passes). A step looks at no more than the 4096
  transitions with the smallest cost, and pass 2 only at symbols that still lead into its end group.
- Rounding for `plain8`: FITQ's rule, `u = clamp(round(w / s) + 128, 1, 255)` with GPTQ feedback one input
  feature at a time through the Cholesky factor of the inverse of the same Hessian, run from the last input
  feature to the first (the direction of our block LDLQ).
- Codes are fixed: no codebook parameter is fitted or stored. `unit` and `centre` are the constants above.

## 6. Size

Per weight: exactly `K` bits in `trellis` (also where it is no integer), plus 32 bits per output feature for `fitq_srow` (and the unchanged
`suh` / `svh`). A `fitq_t4` tensor is the same size as a K4 MCG / MUL1 tensor plus `4 * out` bytes.

## Benchmark FITQ encoders

Run `python scripts/benchmark_fitq_codes.py --json results.json` for every width in `FITQP_CODES`.
To compare the same experts across all widths, add `--real-experts DIR`. Supply a Qwen4-35B-A3B capture
with `layer20-experts.safetensors` and `origin.json`. The latter names the file digest in `files`,
the block widths in `rotation`, and the expert IDs and Hessian metadata under
`layers["20"].chosen.beam` and `layers["20"].raw`. The benchmark reads gate, up and down projections
for each ID. Match `input_sum`, code and beam across builds before comparing `packed_sum` or wall times.

```mermaid
flowchart TD
  A{--real-experts} -->|absent| B[group or core with fixed seeds]
  A -->|directory| C{real_group verifies SHA-256}
  C -->|mismatch| F[Stop]
  C -->|match| D[Weights and raw Hessians]
  B --> E[run once per worker count to warm up]
  D --> E
  E --> G[Timed run calls encode_group on each group]
  G --> H{All groups complete and checksums equal across runs and workers?}
  H -->|no| F
  H -->|yes| I[Median ms per matrix and mean Hessian error]
  style F fill:#fcc,color:#000
```

| `scripts/benchmark_fitq_codes.py` at `6891e58b4` | Current behavior |
| --- | --- |
| Lines 130–147 select five default widths and generate inputs | All FITQp widths, optional captured inputs |
| Lines 125 and 169–178 return and compare the first group | Verify every timed group after the timer stops |
