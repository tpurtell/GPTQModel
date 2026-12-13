# EXL3 reconstruction allocation codebook support

The EXL3 reconstruction-error allocation (RCO) adapter is separate from the
EXL3 checkpoint quantizer and loader. FITQ is a valid `EXL3Config` codebook,
but its RCO option ladder and packed-weight budget are not implemented.

The allocation and saved-plan entry points use a single guard:

```mermaid
flowchart TD
    M["measure: adapter_for(qcfg)"] --> A[EXL3FormatAdapter.__init__]
    P["RCOPlan.from_dict / saved scores"] --> S[adapter_from_settings]
    S --> F[adapter_for]
    F --> A
    A --> Q{"qcfg.codebook?"}
    Q -- fitq --> E["RCOFormatError: FITQ unsupported"]
    Q -- mul1 --> M1["_exl3_mul1_widths: default (2,3,4), explicit 1.5/2.5/3.5 allowed"]
    Q -- "mcg / 3inst" --> W["_widths(EXL3_STAGED_WIDTHS): integer (2,3,4) only"]
    M1 --> O["options / packed_bits / dynamic allocation"]
    W --> O
    style E fill:#ffd4d4,stroke:#b00020,color:#222
```

| Boundary | Before | After |
| --- | --- | --- |
| `gptqmodel/quantization/rco_formats.py:312–314` (prior) | FITQ received the generic staged 2/3/4-width ladder, which contains unsupported FITQ widths. | Reject FITQ before selecting any widths, including an explicit valid native width. |
| `rco_formats.py:319–323` (prior) | Generic packed-bit accounting included sign scales and MCG/MUL1 markers but not FITQ's marker or row scales. | No FITQ RCO budget is produced; the legacy formula is unchanged. |
| `rco_formats.py` half-rate MUL1 | All EXL3 codebooks accepted only integer `(2, 3, 4)`. | `mul1` accepts explicit half-rate options `(1.5, 2.5, 3.5)` (`k1.5`, `k2.5`, `k3.5`) with exact packed-bit accounting (`16 * K` uint16/tile); default ladder remains `(2, 3, 4)`; `mcg` and `3inst` stay fail-closed on fractional widths. |
| Saved EXL3 scores/plans | FITQ settings could enter the same generic adapter. | `adapter_from_settings` routes through the guarded constructor and rejects unsupported codebooks/widths. |

The default 3inst, MCG, and MUL1 option ladders and packed-cost calculation are
unchanged. Ordinary FITQ quantization/loader support is unchanged.

### Half-rate `mul1` on-disk layout and inference backend

Half-rate `mul1` modules (`1.5`, `2.5`, `3.5` bpw; `KA in {1, 2, 3}`, `KB = KA + 1`,
`MASK = 0xAAAA`) alternate `KA` bits on even tile positions and `KA + 1` bits on
odd tile positions across the 256-entry tail-biting ring, storing `16 * KA + 8`
`int16` words per `16×16` tile (`24`, `40`, and `56` words for `1.5`, `2.5`, and
`3.5` bpw, with `bits` saved as a float in checkpoint metadata). Loading half-rate
`mul1` checkpoints for inference requires `BACKEND.EXL3_TORCH`; the native
`BACKEND.EXL3_EXLLAMA_V3` GEMM path currently accepts integer widths only and
fails closed with `NotImplementedError`.

Supporting FITQ in RCO in the future requires the actual supported 2/2.5/3/4/6/8 widths, exact
marker and row-scale storage costs, and backend/materialization validation.
