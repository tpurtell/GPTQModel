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
    A --> Q{"qcfg.codebook == fitq?"}
    Q -- Yes --> E["RCOFormatError: FITQ unsupported"]
    Q -- No --> W["_widths(EXL3_STAGED_WIDTHS)"]
    W --> O["options / packed_bits / dynamic allocation"]
    style E fill:#ffd4d4,stroke:#b00020,color:#222
```

| Boundary | Before | After |
| --- | --- | --- |
| `gptqmodel/quantization/rco_formats.py:312–314` (prior) | FITQ received the generic staged 2/3/4-width ladder, which contains unsupported FITQ widths. | Reject FITQ before selecting any widths, including an explicit valid native width. |
| `rco_formats.py:319–323` (prior) | Generic packed-bit accounting included sign scales and MCG/MUL1 markers but not FITQ's marker or row scales. | No FITQ RCO budget is produced; the legacy formula is unchanged. |
| Saved EXL3 scores/plans | FITQ settings could enter the same generic adapter. | `adapter_from_settings` routes through the guarded constructor and rejects them. |

The 3inst, MCG, and MUL1 option ladders and packed-cost calculation are
unchanged. Ordinary FITQ quantization/loader support is unchanged. Supporting
FITQ in RCO in the future requires the actual supported 4/6/8 widths, exact
marker and row-scale storage costs, and backend/materialization validation.
