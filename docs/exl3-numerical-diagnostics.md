# EXL3 Hessian conditioning, channel scaling, and projection diagnostics

GPT-QModel's EXL3 quantizer couples weight regularization (`regularize`), FP64 Hessian congruence (`regularize_and_transform_hessian_` + `restore_hessian_symmetry_`), block-16 LDLQ (`block_ldl` + `ldlq`), and post-quantization error telemetry (`block_trace` + `reconstruction_error_metrics`).

`quantize_exl3` prepares the normalized covariance `H_mean` first, runs `regularize` to determine bounded output scales `sv` and input scales `su`, and then builds `H_t` and `L` conjugated by unit-RMS signed input scales `su_norm`. This ordering ensures both LDLQ optimization and the reported `hessian_weighted_relative_error` operate on true post-dequant output error rather than unscaled search-space residuals, while preserving the serialized EXL3 checkpoint format (`trellis`, `suh`, `svh`, `mcg`/`mul1`) unchanged.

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
    Entry["quantize_exl3<br/>quant_stream.wait_stream(outer_stream)<br/>record_stream(weight, H)"] --> Body["_quantize_exl3_body"]
    Body --> P1["prepare_capture_H<br/>_prepare_capture_H_locked:<br/>H_mean = H / count, raw_diag, su_signs<br/>stash H_mean on CPU if not single_use"]
    P1 --> P2["regularize(weight_r, su_signs, sv_signs, raw_diag)"]
    P2 --> Skew{"apply_out_scales is None<br/>and not q_fallback?"}
    Skew -- "Yes" --> Energy["Top-2% energy share of H_diag<br/>(no sqrt) < 0.15"]
    Skew -- "No" --> Explicit["Use explicit bool<br/>(False on q_fallback when None)"]
    Energy --> OutScale["Live-column mean via<br/>ref = sum(r^2) / sum(r)<br/>live >= 0.10 * ref, clamp >= 0.10<br/>exact zero cols -> sv = 0"]
    Explicit --> OutScale
    OutScale --> NormSu["_normalize_su_for_hessian(su, su_signs)<br/>su_norm = su / rms(su)"]
    NormSu --> P3["finalize_capture_H(..., su_scale=su_norm)<br/>regularize_and_transform_hessian_ (FP64):<br/>H_eff = D_u S_u H_mean S_u D_u<br/>H_t = Q_k (H_eff + sigma_reg * mean(diag(H_eff)) I) Q_k<br/>restore_hessian_symmetry_"]
    P3 --> CheckFB{"q_fallback<br/>(count==0 or eff_diag_mean < 1e-20)?"}
    CheckFB -- "No" --> LDL["block_ldl(H_t, 16)<br/>L.diagonal().zero_()"]
    CheckFB -- "Yes" --> FB["fallback_quant(weight_r)"]
    LDL --> RunLDLQ["ldlq(weight_r, L)<br/>L.record_stream(quant_stream)<br/>del L"]
    RunLDLQ --> Proxy["True-space proxy (dequantized_weight_space):<br/>E_out = E Q_n diag(sv), W_out = W_r Q_n diag(sv)<br/>subtract reg_addend * ||.||_F^2, scale by su_rms^2"]
    FB --> FBMetric["Unweighted reconstruction MSE<br/>hessian_metric_status = not_applicable_fallback"]
    Proxy --> Pack["pack_trellis + suh/svh (FP16)<br/>outer_stream.wait_stream(quant_stream)"]
    FBMetric --> Pack

    P3 -. "invalid tensor / sigma / symmetry" .-> Err["Raise ValueError / RuntimeError"]
    Proxy -. "CUDA OOM" .-> OOM["hessian_metric_status = out_of_memory<br/>proxy_err = -1.0"]
    style Err fill:#fee,stroke:#b22
    style OOM fill:#fee,stroke:#b22
    style FB fill:#fff4e5,stroke:#c77700
```

## 3. Before / after mechanism comparison

| Mechanism | Prior (`f7d0ca407`) | Shipped replacement |
|---|---|---|
| Input skew heuristic for `apply_out_scales=None` | `quantize.py:1185-1196`: top-2% sum of `H_diag.sqrt()` `< 0.15` (compressed single-channel variance spikes by `1/sqrt(k)`). | `quantize.py:1350-1369`: top-2% share of true activation energy `H_diag` (FP64, clamped `>= 0`) `< EXL3_OUT_SCALE_SKEW_CUTOFF` (`0.15`). |
| Output channel scale normalization and floor | `quantize.py:1205-1228`: divided by all-column `mean(out_rms)`, guarded only `< 1e-30` (amplified dead ReLU² columns up to `1.6e5x`, emitted FP16 subnormals in `svh`). | `quantize.py:1375-1399`: live-column normalization using `ref_scale = sum(r^2)/sum(r)` and `live_mask = r >= 0.10 * ref_scale`, floored at `EXL3_OUT_SCALE_MIN` (`0.10`); exact-zero columns keep `sv = 0.0`. |
| Hessian scaling and regularization placement | `quantize.py:729-748, 807-836`: `finalize_capture_H` ran before `regularize`, using sign-only `su` and adding `reg * I` before signs. | `quantize.py:749-775, 792-1009, 1574-1645`: `prepare_capture_H` -> `regularize` -> `_normalize_su_for_hessian` -> `finalize_capture_H(..., su_scale=su_norm)`. `D_u S_u H_mean S_u D_u` runs before adding `sigma_reg * mean(diag(H_eff)) * I` and FP64 Hadamard congruence, keeping `cond(H_t) <= k/sigma_reg + 1` even on `700,000x` dead-input-row `down_proj`. |
| Reusable `H_data` across projections | `quantize.py:780-781`: returned first projection's cached `H_t` and `L` verbatim. | `quantize.py:849-852, 921-962`: when `not single_use`, retains CPU `H_mean` and re-conjugates per projection's `su_norm` when `su_scale` differs; `single_use=True` skips CPU `H_mean` and `L` copies. |
| Hessian-weighted proxy error | `quantize.py:1480-1498`: `block_trace(E, H_t) / block_trace(W_r, H_t)` in unscaled search space. | `quantize.py:1686-1755`: transforms `E` and `W_r` by `Q_n diag(sv)` (skipped when orthogonal), subtracts `reg_addend * ||.||_F^2`, scales by `su_rms^2`, reporting true `tr(Delta_W^T H_mean Delta_W) / tr(W^T H_mean W)` under `hessian_domain="dequantized_weight_space"`. |
| Cross-stream lifetime and GIL=0 staging | `quantize.py:205-215, 1463`: global unsynchronized `pinned_*` buffers; `del L` without `record_stream(quant_stream)`. | `quantize.py:208-227, 484-491, 610-615, 1128-1133, 1513-1519, 1667-1669`: thread-local `_pinned_tls`, explicit `torch.cuda.device(device)` in multi-GPU loop, `record_stream` on `weight`, `H`, and `L` before freeing. |
| Pass-1 Viterbi anchor and `reconstruct` loader | `quantize.cu:192` read `temp_costs_inc[e]` (step `i=254`); `reconstruct.cu:34` indexed `[t]`. | `quantize.cu:192-198` reads `temp_costs[e]` (final step `i=255`) with `if constexpr (compact) __syncthreads();`; `reconstruct.cu:34` indexes `[s]`. |

## 4. Failure and fallback contracts

| Condition | Contract |
|---|---|
| `count == 0`, `diag_mean < 1e-20`, or `eff_diag_mean < 1e-20` | Enters `fallback_quant`, records `quantizer_path="fallback"`, `hessian_metric_status="not_applicable_fallback"`, `reported_metric_kind="unweighted_reconstruction_mse"`. |
| Non-square / wrong-dtype `H`, invalid `sigma_reg`, or missing symmetry contract | `regularize_and_transform_hessian_` / `restore_hessian_symmetry_` raise `ValueError` or `RuntimeError` fail-closed. |
| Degenerate `X @ W == 0` nullspace in proxy unregularization | Falls back to positive regularized `num_reg / den_reg` when `den_unreg <= 1e-12 * den_reg`. |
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
