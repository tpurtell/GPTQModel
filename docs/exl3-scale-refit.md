<!-- SPDX-License-Identifier: Apache-2.0 -->

# EXL3 scale refit after LDLQ

Block LDLQ chooses the trellis codes for channel scales that were fixed before it ran. With the codes fixed, the
serialized scales can still be fitted to them. `EXL3Config(refit_scales=N)` (or `quant_args["refit_scales"]`) runs that
fit. The default, 0, leaves every packed byte and metric unchanged. The packed format and inference are the same either
way.

```mermaid
flowchart TD
    A["_exl3_finish / _fitq_finish<br/>codes fixed"] --> B{"refit_scales &gt; 0?"}
    B -- no --> P["pack suh, svh, fitq_srow as before"]
    B -- yes --> C{"codebook"}
    C -- "mcg, mul1, 3inst" --> D{"calibrated Hessian built<br/>with this matrix's su?"}
    D -- no --> S["keep scales; record skipped_fallback or<br/>skipped_foreign_hessian_scale"]
    D -- yes --> E["plain FP16 cast = baseline"]
    E --> F["_Problem.sv_step: closed form per column"]
    F --> G["fp16_exponent_shift, FP16 cast,<br/>_Problem.difference in FP64"]
    G --> H["_Problem.su_step: Schur system,<br/>cholesky_ex, 1-D line search"]
    H --> I["fp16_exponent_shift, FP16 cast,<br/>_Problem.difference in FP64"]
    I -- "either kept, rounds left" --> F
    I -- "neither kept, or N rounds done" --> P2["pack the best FP16 scales"]
    E -- OutOfMemoryError --> O["keep scales; record out_of_memory"]
    C -- "every FITQ trellis code:<br/>q3k2, q3k3, q2k2, q2k3, t2, t2p5, t3, t4, t6" --> J["fitq.refit_row_scales: closed form,<br/>FP16 cast, per-column accept"]
    J --> P2
    J -- OutOfMemoryError --> O
    C -- "fitq plain8" --> K["unchanged: ldlq_plain8 already refits"]
    classDef kept fill:#eeeeee,stroke:#888888,color:#333333
    class S,O,K kept
```

| | Before | With `refit_scales > 0` |
| --- | --- | --- |
| `suh`, `svh` of mcg, mul1, 3inst | FP16 cast of the scales chosen before LDLQ | fitted to the codes, kept only if the error drops |
| `fitq_srow` of every FITQ trellis code (FITQp, Q2, SyAv) | RMS of each rotated output, chosen before LDLQ | fitted to the codes, per output |
| `fitq_srow` of FITQ plain8 | fitted inside `ldlq_plain8` | the same |
| codes, markers, FITQ suh / svh | | unchanged, byte for byte |

Before this change `_exl3_finish` cast the pre-LDLQ `su` and `sv` to FP16, and only FITQ's plain8 code refitted its row
scale (inside `ldlq_plain8`).

## Trellis codebooks

The dequantized matrix is `diag(su) Q_k Wq Q_n diag(sv)`. The objective is the error under the undamped covariance: the
LDLQ Hessian with its diagonal regularizer removed.

- `sv` given `su`: each output column is a separate one-dimensional quadratic with a closed-form minimum.
- `su` given `sv`: with `R` the current reconstruction, `X` its error and `G` the covariance, the relative change `d`
  solves `((R R^T) o G + lam I) d = rowsum(R o (G X))`, where `o` is the elementwise product. An exact line search along
  `d` uses the undamped quadratic.
- One step changes no scale by more than a factor of two.
- If a scale would leave FP16's normal range, a power of two moves between `su` and `sv`, which is exact. Where the
  scales span more than that range, avoiding overflow comes first.
- A candidate is kept only if its FP16 values strictly lower the objective, evaluated in FP64, to a value not below
  zero. The Hessian is stored in FP32, so the undamped one can be slightly indefinite; a negative error is round-off.

## FITQ

The refit changes only `fitq_srow`: `suh` (input signs times the FITQp input scales) and `svh` (output signs) are left
as the encode stored them. Each entry of `fitq_srow` takes the FP16 rounding of its closed-form minimum if that
strictly lowers its column's error, again to a value not below zero. The columns are independent, so one pass is enough
and any positive `refit_scales` gives the same result. Padded or dead outputs couple the columns, so for such a matrix
the new scales are kept only if they also strictly lower the error of the delivered outputs. The fit runs in the finish
phase, after every LDLQ variant, so batched and single-matrix calls agree. Every FITQ code goes through the one finish
step, `fitq._fitq_finish`, which hands the refit that code's reference decoder; plain8 refits inside its own LDLQ.

## Metrics and identity

`error_metrics["scale_refit"]` holds the status and, for the trellis codebooks, the error before and after (null when
the cast overflows and there is none). When a refit was kept, `hessian_proxy_precision` is `fp16_refit_scales`: the
reported relative error is that of the serialized `suh` / `svh`. Without one it is `fp32_pre_fp16_cast`. FITQ always
reports `fp32_fp16_row_scales`, because its row scales are FP16 values from the start. A `dynamic` rule can set
`refit_scales` for some modules only. A non-zero value is also part of the checkpoint metadata, the projection
checkpoint request and the remote worker request, so a resumed run never mixes refitted and plain projections.
`scale_refit["plain"]` holds the error fields that the same encode reports differently with the option off.

## Both packages from one encode

The refit never changes a code, so the package without it is the same codes with the plain FP16 scales.
`glm5_core.quantize_projection(s)(..., refit_scales=N, plain_scales=True)` returns them beside the packed result:
`plain.suh` and `plain.svh` for the trellis codebooks, and `plain.fitq_srow` for FITQ. Swap them in, and update the
metrics with `scale_refit["plain"]`, and both match what an encode with `refit_scales=0` returns. So a caller can write a
package with the refit and one without it from a single encode, sharing the code bytes. The entry point validates both
tensor sets. `plain_scales` needs `refit_scales`; the option is off by default.

The proxy error measures fit to the calibration covariance. It does not by itself show better model quality.
Tests: `tests/test_exl3_scale_refit.py` and `tests/test_exl3_scale_refit_config.py`.
