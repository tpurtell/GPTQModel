# EXL3 Hessian conditioning, channel scaling, and projection diagnostics

GPT-QModel's EXL3 quantizer couples weight regularization (`regularize`), FP64 Hessian congruence (`regularize_and_transform_hessian_` + `restore_hessian_symmetry_`), block-16 LDLQ (`block_ldl` + `ldlq`), and post-quantization error telemetry (`block_trace` + `reconstruction_error_metrics`).

`quantize_exl3` prepares the normalized covariance `H_mean` first, runs `regularize` to determine bounded output scales `sv` and input scales `su`, and then builds `H_t` and `L` conjugated by unit-RMS signed input scales `su_norm`. This ordering ensures both LDLQ optimization and the reported `hessian_weighted_relative_error` operate in pre-FP16-cast dequantized weight space (`hessian_proxy_precision="fp32_pre_fp16_cast"`, using FP32 `su`/`sv` prior to FP16 `suh`/`svh` serialization) rather than unscaled search-space residuals, while preserving the serialized EXL3 checkpoint format (`trellis`, `suh`, `svh`, `mcg`/`mul1`) unchanged.

## 1. Previous flow (sign-only Hessian and unfloored output scales)

Before the reordering in `quantize.py`, `finalize_capture_H` transformed `H` and factored `L` using sign-only `su` before `regularize` computed channel magnitudes `|su|` and `|sv|`. On matrices with dead ReLU² output columns and strongly skewed input activations, `H_diag.sqrt()` hid single-channel variance spikes, unfloored `weight /= sv` amplified dead columns before Hadamard-R, and both LDLQ and the proxy omitted `D_u` and `D_v`.

```mermaid
flowchart TD
    A["quantize_exl3 (prior f7d0ca407)"] --> B["finalize_capture_H<br/>sign-only S_u, H_t = Q_k S_u (H_mean + reg I) S_u Q_k<br/>L = block_ldl(H_t)"]
    B --> C["regularize<br/>skew on sqrt(H_diag)<br/>sv = rms / mean(rms), guard only 1e-30"]
    C --> D["ldlq(weight_r, L)<br/>optimizes unscaled E^T H_t E"]
    D --> E["block_trace(E, H_t) / block_trace(W_r, H_t)<br/>omits D_u and D_v"]
    C -. "dead cols < 1e-3 + spike" .-> F["Blown-up su + FP16 svh subnormals<br/>121x blind proxy gap"]
    style F fill:#fee,stroke:#b22
```

## 2. Current flow (reordered preparation, bounded `out_scales`, `D_u`-conjugated `H_t`, true-space proxy)

```mermaid
flowchart TD
    Entry["quantize_exl3"] --> Admit["exl3_host_reservation"]
    Admit -->|"Admitted"| Stream["quant_stream.wait_stream(outer_stream)<br/>record_stream(weight, H)"]
    Admit -->|"Insufficient available memory without an active owner"| Deny["Raise MemoryError"]
    Stream --> Body["_quantize_exl3_body"]
    style Deny fill:#fee,stroke:#b22
    Body --> P1["prepare_capture_H<br/>_prepare_capture_H_locked:<br/>H_mean = H / count, raw_diag, su_signs, raw_q_fallback<br/>stash H_mean on CPU if not single_use"]
    P1 --> P2["regularize(weight_r, su_signs, sv_signs, raw_diag)"]
    P2 --> Skew{"apply_out_scales is None<br/>and not raw_q_fallback?"}
    Skew -- "Yes" --> Energy["Top-2% energy share of H_diag<br/>(no sqrt) < 0.15"]
    Skew -- "No" --> Explicit["Use explicit bool<br/>(False on raw_q_fallback when None)"]
    Energy --> OutScale["Live-column mean via<br/>ref = sum(r^2) / sum(r)<br/>live >= 0.10 * ref, clamp >= 0.10<br/>exact zero cols -> sv = 0"]
    Explicit --> OutScale
    OutScale --> NormSu["_normalize_su_for_hessian(su, su_signs)<br/>su_norm = su / rms(su)"]
    NormSu --> P3["finalize_capture_H(..., su_scale=su_norm)<br/>regularize_and_transform_hessian_ (FP64):<br/>H_eff = D_u S_u H_mean S_u D_u<br/>H_t = Q_k (H_eff + sigma_reg * mean(diag(H_eff)) I) Q_k<br/>restore_hessian_symmetry_"]
    P3 --> CheckFB{"per-projection q_fallback<br/>(raw_q_fallback or eff_diag_mean < 1e-20)?<br/>never mutates shared raw_q_fallback"}
    CheckFB -- "No" --> LDL["block_ldl(H_t, 16)<br/>L.diagonal().zero_()"]
    CheckFB -- "Yes" --> FB["fallback_quant(weight_r)"]
    LDL --> RunLDLQ["ldlq(weight_r, L)<br/>L.record_stream(quant_stream)<br/>del L"]
    RunLDLQ --> Proxy["Pre-FP16-cast proxy (_resolve_hessian_proxy_metrics):<br/>E_out = E Q_n diag(sv), W_out = W_r Q_n diag(sv)<br/>subtract reg_addend * _chunked_frobenius_sq(.), scale by su_rms^2"]
    Proxy --> Cancel{"den_unreg > 1e-4 * den_reg<br/>and num_unreg >= 0?"}
    Cancel -- "Yes" --> OkMetric["hessian_metric_status = ok<br/>hessian_domain = dequantized_weight_space<br/>hessian_proxy_precision = fp32_pre_fp16_cast"]
    Cancel -- "No" --> RegFB["hessian_metric_status = regularized_fallback<br/>or unreliable_trace (fail-closed in calibrated verifiers)<br/>hessian_domain = regularized_dequantized_weight_space"]
    FB --> FBMetric["Unweighted reconstruction MSE<br/>hessian_metric_status = not_applicable_fallback"]
    OkMetric --> Pack["pack_trellis + suh/svh (FP16)<br/>outer_stream.wait_stream(quant_stream)"]
    RegFB --> Pack
    FBMetric --> Pack

    P3 -. "invalid tensor / sigma / symmetry" .-> Err["Raise ValueError / RuntimeError"]
    Proxy -. "CUDA OOM" .-> OOM["hessian_metric_status = out_of_memory<br/>proxy_err = -1.0"]
    style Err fill:#fee,stroke:#b22
    style OOM fill:#fee,stroke:#b22
    style RegFB fill:#fee,stroke:#b22
    style FB fill:#fff4e5,stroke:#c77700
```

## 3. Before / after mechanism comparison

| Mechanism | Prior (`f7d0ca407`) | Shipped replacement |
|---|---|---|
| Input skew heuristic for `apply_out_scales=None` | `quantize.py:1185-1196`: top-2% sum of `H_diag.sqrt()` `< 0.15` (compressed single-channel variance spikes by `1/sqrt(k)`). | `quantize.py:1512-1531`: top-2% share of true activation energy `H_diag` (FP64, clamped `>= 0`) `< EXL3_OUT_SCALE_SKEW_CUTOFF` (`0.15`). |
| Output channel scale normalization and floor | `quantize.py:1205-1228`: divided by all-column `mean(out_rms)`, guarded only `< 1e-30` (amplified dead ReLU² columns up to `1.6e5x`, emitted FP16 subnormals in `svh`). | `quantize.py:1539-1561`: live-column normalization using `ref_scale = sum(r^2)/sum(r)` and `live_mask = r >= 0.10 * ref_scale`, floored at `EXL3_OUT_SCALE_MIN` (`0.10`); exact-zero columns keep `sv = 0.0`. |
| Hessian scaling and regularization placement | `quantize.py:729-748, 807-836`: `finalize_capture_H` ran before `regularize`, using sign-only `su` and adding `reg * I` before signs. | `quantize.py:750-777, 793-1039, 1736-1812`: `prepare_capture_H` -> `regularize` -> `_normalize_su_for_hessian` -> `finalize_capture_H(..., su_scale=su_norm)`. `D_u S_u H_mean S_u D_u` runs before adding `sigma_reg * mean(diag(H_eff)) * I` and FP64 Hadamard congruence, keeping `cond(H_t) <= k/sigma_reg + 1` even on `700,000x` dead-input-row `down_proj`. |
| Reusable `H_data` across projections & fallback isolation | `quantize.py:780-781`: returned first projection's cached `H_t` and `L` verbatim. | `quantize.py:849-872, 914-1039`: when `not single_use`, retains CPU `H_mean` and re-conjugates per projection's `su_norm` (or sign-only `su`). Keeps raw-capture `H_data["raw_q_fallback"]` isolated from per-projection `eff_diag_mean < 1e-20` fallback (`_cached_q_fallback`) so a low-effective first projection never poisons shared `H_data` for subsequent projections. `single_use=True` (also set in `glm5_core.py:74`) skips CPU `H_mean` and `L` copies. |
| Hessian-weighted proxy error & fail-closed cancellation | `quantize.py:1480-1498`: `block_trace(E, H_t) / block_trace(W_r, H_t)` in unscaled search space. | `quantize.py:1368-1496, 1850-1950`: transforms `E` and `W_r` by `Q_n diag(sv)` (skipped when orthogonal), subtracts `reg_addend * _chunked_frobenius_sq(.)` (1024-row blocks), scales by `su_rms^2`, and resolves via `_resolve_hessian_proxy_metrics` under `hessian_domain="dequantized_weight_space"` and `hessian_proxy_precision="fp32_pre_fp16_cast"`. Undamped cancellation or negative numerator fails closed as `hessian_metric_status="regularized_fallback"` / `"unreliable_trace"` under `"regularized_dequantized_weight_space"`. |
| Cross-stream lifetime and GIL=0 staging | `quantize.py:205-215, 1463`: global unsynchronized `pinned_*` buffers; `del L` without `record_stream(quant_stream)`. | `quantize.py:209-228, 485-492, 611-616, 1161-1166, 1675-1681, 1834-1836`: thread-local `_pinned_tls`, explicit `torch.cuda.device(device)` in multi-GPU loop, `record_stream` on `weight`, `H`, and `L` before freeing. |
| Pass-1 Viterbi anchor and `reconstruct` loader | `quantize.cu:192` read `temp_costs_inc[e]` (step `i=254`); `reconstruct.cu:34` indexed `[t]`. | `quantize.cu:192-198` reads `temp_costs[e]` (final step `i=255`) with `if constexpr (compact) __syncthreads();`; `reconstruct.cu:34` indexes `[s]`. |

## 4. Failure and fallback contracts

| Condition | Contract |
|---|---|
| Raw capture `count == 0` or `diag_mean < 1e-20` | Sets `H_data["raw_q_fallback"] = True`; every projection sharing `H_data` enters `fallback_quant` with `quantizer_path="fallback"`, `hessian_metric_status="not_applicable_fallback"`, `hessian_proxy_precision=None`, `reported_metric_kind="unweighted_reconstruction_mse"`. |
| Per-projection `eff_diag_mean < 1e-20` on shared `H_data` | Only that projection enters `fallback_quant` (`_cached_q_fallback` tracks the cached tuple). `H_data["raw_q_fallback"]` and `H_data["q_fallback"]` stay `False`, so subsequent projections sharing `H_data` still receive unpoisoned `apply_out_scales` skew selection and full LDLQ from `H_data["H_mean"]`. |
| Non-square / wrong-dtype `H`, invalid `sigma_reg`, or missing symmetry contract | `regularize_and_transform_hessian_` / `restore_hessian_symmetry_` raise `ValueError` or `RuntimeError` fail-closed. |
| Undamped proxy cancellation (`den_unreg <= 1e-4 * den_reg`) or negative numerator (`num_unreg < 0`) | Never clamps into `status="ok"` + `dequantized_weight_space`. When regularized trace is positive and finite, emits `hessian_metric_status="regularized_fallback"`, `hessian_domain="regularized_dequantized_weight_space"`, `reported_metric_kind="regularized_hessian_weighted_relative_error"`; when even regularized trace is nonpositive/negative/nonfinite, emits `hessian_metric_status="unreliable_trace"` with `None` metrics and `proxy_err=-1.0`. Calibrated verifiers (`glm5_core`, `step5_core`, `kimi_k3_core_format`, `exl3_remote`) reject non-`"ok"` status fail-closed, and `exl3_error_ledger.derive_family_records` marks any family containing a non-`"ok"` projection `"incomplete"`. |
| Pre-FP16-cast proxy vs packed FP16 scale replay | `hessian_proxy_precision="fp32_pre_fp16_cast"` explicitly marks that the proxy evaluates FP32 `su`/`sv` before FP16 `suh`/`svh` serialization. At `K=8` (`~2e-6` trellis NMSE), FP16 `suh`/`svh` rounding (`~2.4e-4` step) adds a `~9e-7` replay floor outside the pre-cast proxy (explaining the measured `0.705x` K8 `proxy/cal` ratio below). |
| CUDA OOM during proxy `block_trace` | Records `hessian_metric_status="out_of_memory"` and returns `proxy_err = -1.0` without aborting packing. |

## 5. Measured GPU validation (`NVIDIA RTX PRO 6000 Blackwell`, SM120, `MUL1`, `sigma_reg=0.025`, `seed=787`)

Measured on real `Amazon-FMR/Ergo-bf16` weights (`f47e685ec4b5095a0880e05cc514a4026859f9ed`), with `L56 E167` evaluated on the sealed exact 29,215-row calibration / 5,837-row held-out replay packet (`manifest` SHA256 `00f05a5a...`):

| Projection | Arm / Mode | `used out_scales` | Internal proxy | Cal FP64 direct NMSE | Held-out BF16 direct NMSE | `proxy / cal` | `svh` subnormals |
|---|---|---|---:|---:|---:|---:|---:|
| `L56 E167 up_proj` (K4) | Baseline `f7d0ca407` (`None`) | `True` | `0.01965%` | `2.30515%` | `2.38634%` | `0.0085x` (`117x` blind) | `848` |
| `L56 E167 up_proj` (K4) | Fixed (`None`) | `False` | `0.06811%` | `0.06824%` | `0.10136%` | `0.9980x` | `0` |
| `L56 E167 up_proj` (K4) | Fixed (`True` forced) | `True` | `0.03437%` | `0.03451%` | `0.05133%` | `0.9958x` | `0` |
| `L56 E167 down_proj` (K4) | Baseline `f7d0ca407` (`None`) | `True` | `0.08221%` | `0.04959%` | `0.08540%` (norm) / `0.04462%` (raw) | `1.6577x` | `0` |
| `L56 E167 down_proj` (K4) | Fixed (`None`) | `False` | `0.04864%` | `0.04879%` | `0.07359%` (norm) / `0.04208%` (raw) | `0.9968x` | `0` |
| `L01 E0 up_proj` (K4) | Baseline `f7d0ca407` (`None`) | `True` | `0.24762%` | `0.25478%` | `0.88572%` | `0.9719x` | `75` |
| `L01 E0 up_proj` (K4) | Fixed (`None`) | `True` | `0.06880%` | `0.06910%` | `0.26558%` | `0.9956x` | `0` |
| `L53 shared_up_proj` (K6) | Baseline `f7d0ca407` (`None`) | `True` | `0.00214%` | `0.01370%` | `0.01586%` | `0.1560x` | `653` |
| `L53 shared_up_proj` (K6) | Fixed (`None`) | `False` | `0.00287%` | `0.00299%` | `0.00488%` | `0.9584x` | `0` |
| `L53 shared_up_proj` (K8) | Baseline `f7d0ca407` (`None`) | `True` | `0.00015%` | `0.00110%` | `0.00175%` | `0.1409x` | `653` |
| `L53 shared_up_proj` (K8) | Fixed (`None`) | `False` | `0.00020%` | `0.00029%` | `0.00081%` | `0.7050x` | `0` |

## 6. Contracts preserved

- `hessian_numerical_contract` remains `"signed-block-hadamard-congruence-fp64-v1"` and `hessian_regularization_placement` remains `"before-fp64-congruence"` for full compatibility with existing remote/core verifiers (`glm5_core`, `kimi_k3_core_format`, `step5_core`, `exl3_remote`).
- `reconstruction.domain` remains `"regularized_exl3_search_space"`.
- Serialized EXL3 tensors (`trellis`, `suh`, `svh`, `mcg`/`mul1`) and all EXL3 inference kernels are bit-compatible with existing checkpoints.

## Host working storage during EXL3 quantization

`quantize_exl3` reserves host tensor storage before opening the projection's
quantization stream. `exl3_cpu_offload_scratch_bytes` accepts the padded
`(input_rows, output_columns)`. Weight matrices above 500,000,000 cells
use host work buffers. An explicitly CPU-resident Hessian requires
admission at every projection size. On Linux, the process pool checks
MemAvailable and the limits and clean inactive file pages of visible
memory-cgroup ancestors. Threads wait in FIFO order. A second positive
reservation by the same thread raises `RuntimeError`.
Callers running several processes must budget their combined work and outputs.

```mermaid
flowchart TD
    A["quantize_exl3"] --> B["exl3_cpu_offload_scratch_bytes"]
    B --> C["exl3_host_reservation"]
    C -->|"Insufficient room, another projection active"| D["Wait for release and remeasure"]
    D --> C
    C -->|"Insufficient room, no active reservation"| F["Raise MemoryError before stream setup"]
    C -->|"Admitted"| E["_quantize_exl3_body"]
    E --> Q["Form the residual, release weight_q for packed-only output"]
    Q --> G["reconstruction_error_metrics"]
    G --> H["Reduce reference.square, then error.square and its tile SSE"]
    H --> I["Release error square, reduce absolute error once"]
    I --> J["Summarize tiles and check finite blocks"]
    E -->|"Return or exception"| K["Release reservation and notify waiters"]
    style F fill:#fee,stroke:#b22
```

| Location at `36fc91841` | Previous allocation or decision | Current mechanism |
|---|---|---|
| `quantize.py:661` | LDLQ checks finiteness over an entire matrix. | `_all_finite` checks bounded host slices. |
| `quantize.py:1394–1436` | Both squared matrices stay live during absolute-error and finiteness checks. | `reconstruction_error_metrics` releases each full-size temporary before the next allocation. |
| `quantize.py:1780–1804` | A worker acquires its stream immediately. | `quantize_exl3` reserves the named host bytes before stream setup. |
| `quantize.py:1954` | The packed-only path retains the dense output through all diagnostics and returns it. | The packed-only path releases the dense output after forming the residual and returns `None` in its tuple slot. |

For the stored 8192×262144 Ergo head, packed-only reconstruction holds the
FP32 regularized weights, residual and one diagnostic matrix, INT16 indices,
and one FP32 value per 16×16 tile. This is 28 GiB + 32 MiB, plus a 256 MiB
transformed Hessian in single-use mode. Requesting a dense reconstruction
retains another 8 GiB through the diagnostics. These are tensor byte counts.
Other live allocations and caller-owned retained outputs consume additional
host capacity.

The reservation includes reusable host Hessian caches, optional verbose
source copies, and the larger of the factorization and reconstruction phases.
All floating-point reductions still use their original shape, strides,
dtype and Torch operation. Only the boolean finiteness predicate is partitioned.

## Expert preparation and global scale selection

The default keeps FP64 signed-Hadamard congruence, FP32 Hessian storage and
factorization, and golden-section search (GSS). Three independent opt-ins on
`EXL3Config` and the corresponding quantizer argument dictionaries enter
projection checkpoint identities. Only MCG and MUL1 accept fast search and drift.
These options leave the packed format unchanged.

| Previous mechanism (exl3_lib at a7a3dd467931) | Selected path |
|---|---|
| Per-projection congruence and factor in quantize.py lines 2159–2167 and fitq.py lines 1385–1391 | `batch_ldl=True` groups fresh private captures. It factors the FP32 stored Hessian in FP64, then returns FP32 L. This can change codes relative to FP32 factorization. |
| Wrapped diagonal GSS in quantize.py lines 1366–1443 | `g_scale_mode="fast_batch"` probes three scales per MCG or MUL1 projection in one tile encode. |
| Scale applied unchanged in quantize.py lines 1893–1899 | `ldlq_drift=True` multiplies the selected scale by 1.018 at K2 and 1.004 at K3, independently of search mode. |

```mermaid
flowchart TD
  T["quantize_trellis_many"] --> R["_prepare_trellis_chunk"]
  R --> S{"fast_batch, MCG or MUL1,<br/>one device and search enabled?"}
  S -->|yes| B["g_scale_search_batch"]
  S -->|default or unsupported| G["g_scale_gss"]
  S -->|search disabled| D["Unit scale"]
  B -->|OOM| G
  B -->|nonfinite| F["Raise RuntimeError"]
  B --> A["Apply scale and optional ldlq_drift"]
  G --> A
  A --> P{"_prefactor_private<br/>batch_ldl and fresh single_use?"}
  D --> P
  Q["quantize_fitq_many"] --> P
  P -->|yes| H["_batch_congruence and block_ldl_batch"]
  P -->|no| L["finalize_capture_H with scalar factor or cache"]
  H -->|workspace OOM| L
  H -->|non-PD or no energy| X["Unweighted fallback for that projection"]
  H -->|success| C["Publish private H and L"]
  C --> M["Trellis or FITQ LDLQ"]
  L --> M
  L -->|no energy| X
  L -->|non-PD| E["Raise LinAlgError"]
  H -->|nonfinite| V["Raise ValueError"]
  classDef failure fill:#fee,stroke:#b00,color:#600
  class F,X,E,V failure
```

Scale search sorts all tiles by RMS and includes every tile above twice the
projection RMS and the maximum. Each remaining rank interval contributes one
seeded uniform draw, with its squared error weighted by the interval size.
The three probes are centered at 0.95 for MCG and 1.0 for MUL1, spaced by
0.15. A convex fit with a vertex inside the bracket selects that vertex.
Otherwise the best measured probe wins, favoring the center on ties.
`scale_search_mse` records the lowest **measured** probe error before
interpolation and drift. The actual selected scale is recorded separately.

Run `python scripts/benchmark_exl3_batch_prepare.py gate_up.pt down.pt` with
captured lists of native weights and undamped Hessians. The harness excludes a
warm-up, alternates order and reports per-projection FP64 error on decoded
packed tensors, normalized by reference energy with and without the Hessian.
These measurements cover calibration only.
