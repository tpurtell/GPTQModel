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
    C -- "fitq t2, t2p5, t3, t4, t6" --> J["fitq.refit_row_scales: closed form,<br/>FP16 cast, per-column accept"]
    J --> P2
    C -- "fitq plain8" --> K["unchanged: ldlq_plain8 already refits"]
```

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
- If a scale would leave FP16's normal range, a power of two moves between `su` and `sv`, which is exact.
- A candidate is kept only if its FP16 values strictly lower the objective, evaluated in FP64.

## FITQ

`suh` and `svh` stay pure signs. Each entry of `fitq_srow` takes the FP16 rounding of its closed-form minimum if that
strictly lowers its column's error. The columns are independent, so one pass is enough and any positive `refit_scales`
gives the same result. Padded or dead outputs couple the columns, so for such a matrix the new scales are kept only if
they also strictly lower the error of the delivered outputs. The fit runs in `_fitq_finish`, after every LDLQ variant, so batched and single-matrix calls
agree.

## Metrics and identity

`error_metrics["scale_refit"]` holds the status and, for the trellis codebooks, the error before and after. When a refit
was kept, `hessian_proxy_precision` is `fp16_refit_scales` and the reported relative error is that of the serialized
scales. A non-zero value is also part of the checkpoint metadata, the projection checkpoint request and the remote worker
request, so a resumed run never mixes refitted and plain projections.

The proxy error measures fit to the calibration covariance. It does not by itself show better model quality.
Tests: `tests/test_exl3_scale_refit.py` and `tests/test_exl3_scale_refit_config.py`.
