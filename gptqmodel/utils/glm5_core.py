# SPDX-License-Identifier: Apache-2.0
"""Bounded GLM MLA/DSA source loading and calibrated EXL3 core stages.

Every returned checkpoint tensor owns its storage. Only one safetensors reader
is retained; routed experts stay on meta until their current layer needs them.
Calibration orchestration and recovery policy remain with the caller.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import torch
from torch import nn

from ..exllamav3.modules.quant.exl3_lib.refit import PLAIN_PREFIX
from .exl3_router_candidates import bind_sigmoid_grouped_router_recovery, learned_router_ranked_choices
from .kimi_k3_core_format import marked_codebook, reconstruct_core_projection, validate_core_tensors
from .kimi_k3_core_stream import DenseRawHessian, capture_linear_input
from .tf32 import TF32_OFF, cuda_matmul_uses_tf32


_HESSIAN_CONTRACT = "signed-block-hadamard-congruence-fp64-v1"


def _quantizer():
    # Header-only tools must not build a CUDA extension at import time.
    from ..exllamav3.modules.quant.exl3_lib import quantize
    return quantize


def _projection_inputs(weight, raw_hessian, *, bits, seed, sigma, device, codebook, apply_out_scales, fitq_keep,
                       refit_scales=0, plain_scales=False, fitq_input_scales=False, rotation=None,
                       _validated_hessians: dict | None = None, _raw_remaining: dict | None = None,
                       _deferred_checks: list | None = None):
    """Validate one projection and stage its working copy, owned raw Hessian and quantizer arguments."""
    marked = marked_codebook(codebook)
    if marked is None:
        raise ValueError("unsupported EXL3 codebook")
    if apply_out_scales is not None and not isinstance(apply_out_scales, bool):
        raise ValueError("apply_out_scales must be None, True, or False")
    # FITQ also takes 2.5 (q3k2p5), 3.5 (q2k3p5), 4.5 (q3k4p5) and 5.5 (q3k5p5), MUL1 half-rate 1.5 / 2.5 / 3.5.
    fractional = (
        (codebook == "fitq" and isinstance(bits, float) and bits in (2.5, 3.5, 4.5, 5.5))
        or (codebook == "mul1" and isinstance(bits, float) and bits in (1.5, 2.5, 3.5))
    )
    if ((isinstance(bits, bool) or not isinstance(bits, int) or not 1 <= bits <= 8) and not fractional
            or isinstance(seed, bool) or not isinstance(seed, int)
            or isinstance(sigma, bool) or not isinstance(sigma, (int, float))
            or not math.isfinite(sigma) or sigma <= 0):
        raise ValueError("GLM projection requires integer bits in 1..8 (FITQ also 2.5/3.5/4.5/5.5, MUL1 also 1.5/2.5/3.5), "
                         "integer seed and positive finite sigma")
    if not marked.supports(bits):
        raise ValueError(f"the {codebook.upper()} codebook does not support {bits} bits")
    if (not isinstance(weight, torch.Tensor) or weight.ndim != 2
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or min(weight.shape) <= 0 or weight.shape[1] % 128):
        raise ValueError("invalid native GLM projection geometry or dtype")
    target = torch.device(device)
    if target.type == "cuda" and cuda_matmul_uses_tf32():
        raise ValueError(f"quantization products require IEEE FP32 matmul: {TF32_OFF} (NVIDIA's PyTorch images turn it on "
                         "with TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1)")
    raw_id = id(raw_hessian) if isinstance(raw_hessian, dict) else None
    rem = None
    if _raw_remaining is not None and raw_id is not None and raw_id in _raw_remaining:
        rem = _raw_remaining[raw_id] - 1
        _raw_remaining[raw_id] = rem
    cached_h = None if (_validated_hessians is None or raw_id is None) else _validated_hessians.get(raw_id)
    if cached_h is not None and tuple(cached_h[0].shape) == (weight.shape[1], weight.shape[1]):
        H_staged, h_count, identity_rows = cached_h
        if rem == 0:
            H_copy = H_staged
            _validated_hessians.pop(raw_id, None)
        else:
            H_copy = H_staged.clone()
    else:
        if (not isinstance(raw_hessian, dict) or raw_hessian.get("finalized") is not False
                or isinstance(raw_hessian.get("count"), bool)
                or not isinstance(raw_hessian.get("count"), int) or raw_hessian["count"] <= 0):
            raise ValueError("calibration requires a fresh raw Hessian and positive sample count")
        identity_rows = raw_hessian.get("identity_rows", 0)
        if (isinstance(identity_rows, bool) or not isinstance(identity_rows, int)
                or not 0 <= identity_rows <= raw_hessian["count"]):
            raise ValueError("invalid declared synthetic row count")
        H = raw_hessian.get("H")
        if (not isinstance(H, torch.Tensor) or H.dtype != torch.float32
                or tuple(H.shape) != (weight.shape[1], weight.shape[1])):
            raise ValueError("invalid raw calibration Hessian")
        if _deferred_checks is not None and H.device == target and target.type == "cuda":
            _deferred_checks.append(("invalid raw calibration Hessian", torch.isfinite(H).all() & (H.diagonal().sum() > 0)))
        else:
            if not bool(torch.isfinite(H).all()) or float(H.diagonal().sum()) <= 0:
                raise ValueError("invalid raw calibration Hessian")
        h_count = raw_hessian["count"]
        H_staged = H.to(device=target, copy=True)
        if _validated_hessians is not None and raw_id is not None and (rem is None or rem > 0):
            _validated_hessians[raw_id] = (H_staged, h_count, identity_rows)
            H_copy = H_staged.clone()
        else:
            H_copy = H_staged
    if _deferred_checks is not None and weight.device == target and target.type == "cuda":
        if weight.shape[0] <= 4096:
            _deferred_checks.append(("nonfinite GLM projection", torch.isfinite(weight).all()))
        else:
            for chunk in weight.split(4096, dim=0):
                _deferred_checks.append(("nonfinite GLM projection", torch.isfinite(chunk).all()))
    else:
        if weight.shape[0] <= 4096:
            if not bool(torch.isfinite(weight).all()):
                raise ValueError("nonfinite GLM projection")
        else:
            for chunk in weight.split(4096, dim=0):
                if not bool(torch.isfinite(chunk).all()):
                    raise ValueError("nonfinite GLM projection")
    shape = list(weight.shape)
    outputs, inputs = shape
    stored_outputs = math.ceil(outputs / 128) * 128
    work_dev = target if weight.device == target else weight.device
    if outputs == stored_outputs:
        working = torch.empty((inputs, stored_outputs), device=work_dev, dtype=torch.float32)
        working.copy_(weight.T)
    else:
        working = torch.zeros((inputs, stored_outputs), device=work_dev, dtype=torch.float32)
        working[:, :outputs].copy_(weight.T)
    raw = {"H": H_copy, "count": h_count, "finalized": False, "single_use": True}
    if _validated_hessians is not None and raw_id is not None:
        raw["_shared_raw_key"] = raw_id
    args = {"K": bits, "seed": seed, "sigma_reg": float(sigma), "devices": [target], "codebook": codebook, "apply_out_scales": apply_out_scales}
    if fitq_keep is not None:
        if marked.marker_suffix != "fitq" or isinstance(fitq_keep, bool) or not isinstance(fitq_keep, int) or not 1 <= fitq_keep <= 4096:
            raise ValueError("fitq_keep is the FITQ beam width, an integer in 1..4096")
        args["fitq_keep"] = fitq_keep
    if isinstance(refit_scales, bool) or not isinstance(refit_scales, int) or refit_scales < 0:
        raise ValueError("refit_scales is a non-negative integer")
    if refit_scales and marked.marker_suffix == "fitq":
        raise ValueError("refit_scales is for the other codebooks: FITQ always refits its row scales")
    if refit_scales:
        args["refit_scales"] = refit_scales
    if not isinstance(plain_scales, bool) or plain_scales and not refit_scales:
        raise ValueError("plain_scales is a bool and needs refit_scales")
    if plain_scales:
        args["plain_scales"] = True
    if not isinstance(fitq_input_scales, bool) or fitq_input_scales and marked.marker_suffix != "fitq":
        raise ValueError("fitq_input_scales is a bool, for the FITQ codebook only")
    if fitq_input_scales:
        args["fitq_input_scales"] = True
    # A codebook that states its rotation (FITQ) needs the (input, output) block widths; the classic layout implies
    # 128 x 128 and takes none.
    if marked.states_rotation != (rotation is not None):
        raise ValueError(f"the {codebook.upper()} codebook " + ("needs the (input, output) rotation block widths"
                                                                 if marked.states_rotation else "takes no rotation"))
    if rotation is not None:
        _quantizer().rotation_of({"rotation": rotation}, inputs, stored_outputs)
        args["rotation"] = tuple(rotation)
    return working, raw, args, shape, raw_hessian["count"], identity_rows


def _projection_outputs(packed, args, shape, count, identity_rows, *, bits, codebook):
    """Check one quantized projection's metrics and tensors; returns (packed, metrics, evidence)."""
    metrics = args.get("error_metrics", {})
    required = {"quantizer_path": "hessian_ldlq", "hessian_metric_status": "ok",
        "hessian_numerical_contract": _HESSIAN_CONTRACT, "hessian_transform_compute_dtype": "torch.float64",
        "hessian_storage_dtype": "torch.float32", "hessian_sample_count": count}
    if any(metrics.get(key) != value for key, value in required.items()):
        raise ValueError("projection did not use calibrated FP64-congruence LDLQ")
    if metrics.get("hessian_domain") not in (None, "dequantized_weight_space"):
        raise ValueError("projection did not produce undamped dequantized weight-space metrics")
    for key in ("reported_metric_value", "hessian_weighted_error_numerator",
                "hessian_weighted_reference_denominator", "hessian_weighted_relative_error"):
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid calibrated projection metric: {key}")
    if metrics["hessian_weighted_reference_denominator"] <= 0:
        raise ValueError("calibrated reference energy must be positive")
    packed = {key: value.detach().cpu() for key, value in packed.items()}
    plain = {key: value for key, value in packed.items() if key.startswith(PLAIN_PREFIX)}
    if bool(plain) != bool(args.get("plain_scales")):
        raise ValueError("quantizer returned plain scales that were not asked for, or none that were")
    stored = {key: value for key, value in packed.items() if key not in plain}
    evidence = validate_core_tensors(stored, shape, codebook=codebook)
    if evidence["bits"] != bits:
        raise ValueError("quantizer returned a different bitrate")
    if plain:
        # The package without the refit: the same codes with the plain scales swapped in.
        names = {key[len(PLAIN_PREFIX):] for key in plain}
        if names != {"suh", "svh"}:
            raise ValueError(f"plain scales must be exactly suh and svh, not {sorted(names)}")
        swapped = validate_core_tensors(stored | {key[len(PLAIN_PREFIX):]: value for key, value in plain.items()},
                                        shape, codebook=codebook)
        if swapped["bits"] != bits:
            raise ValueError("the package without the refit has a different bitrate")
        refit = metrics.get("scale_refit")
        fields = refit.get("plain") if isinstance(refit, dict) else None
        if not isinstance(fields, dict) or fields.get("hessian_metric_status", "ok") != "ok":
            raise ValueError("the package without the refit has no calibrated metrics")
        for key in ("reported_metric_value", "hessian_weighted_error_numerator", "hessian_weighted_relative_error"):
            value = fields.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {key} of the package without the refit")
    evidence.update(hessian_rows=count, identity_rows=identity_rows,
                    replay="serialized-exl3-fp16-scales-reconstructed-then-native-output-crop")
    return packed, metrics, evidence


@torch.no_grad()
def quantize_projection(weight, raw_hessian, *, bits=6, seed=787, sigma=.025, device="cuda:0", codebook="mcg", apply_out_scales=None, fitq_keep=None, refit_scales=0, plain_scales=False, fitq_input_scales=False, rotation=None):
    """Quantize native [output,input] storage with an owned raw FP32 XTX copy.

    No identity rows are invented here. If routed recovery supplied such rows,
    its declared ``identity_rows`` count is retained in the returned evidence.
    Dense callers omit that key and therefore declare zero synthetic rows.

    ``refit_scales`` refits the stored scales once the codes are fixed (rounds; 0, the default, changes nothing).
    With ``plain_scales`` the packed result also holds ``plain.<name>`` for each scale tensor the refit may change:
    the package without the refit is the packed tensors with those swapped in, and the metrics updated with
    ``metrics["scale_refit"]["plain"]`` (without ``scale_refit``) are what an encode with the option off reports.
    FITQ takes neither: it always refits its row scales. ``fitq_input_scales`` (FITQ only) stores this projection's own
    input-channel scales in ``suh`` instead of signs alone. ``rotation`` (FITQ only, and required there) is the
    (input, output) Hadamard block width pair the packed sign records carry.
    """
    working, raw, args, shape, count, identity_rows = _projection_inputs(
        weight, raw_hessian, bits=bits, seed=seed, sigma=sigma, device=device, codebook=codebook,
        apply_out_scales=apply_out_scales, fitq_keep=fitq_keep, refit_scales=refit_scales,
        plain_scales=plain_scales, fitq_input_scales=fitq_input_scales, rotation=rotation)
    _, _, packed = _quantizer().quantize_exl3(working, raw, args, return_weight_q=False)
    return _projection_outputs(packed, args, shape, count, identity_rows, bits=bits, codebook=codebook)


PROJECTIONS_MAX_BATCH = 16           # projections staged on the device per batched quantizer call


@torch.no_grad()
def quantize_projections(items, *, bits=6, seed=787, sigma=.025, device="cuda:0", codebook="mcg", apply_out_scales=None, fitq_keep=None, refit_scales=0, plain_scales=False, fitq_input_scales=False, rotation=None, max_batch=PROJECTIONS_MAX_BATCH):
    """``quantize_projection`` of several ``(weight, raw_hessian)`` pairs with one set of arguments.

    Bit-identical to calling ``quantize_projection`` on each pair in order. ``items`` is
    consumed lazily, at most ``max_batch`` pairs at a time, so a caller's tensors can be
    freed as their chunk finishes. A codebook with a batched quantizer (FITQ) gets each
    chunk of two or more pairs in one call, each staged copy released once validated; any
    other codebook, and a lone pair, is quantized one projection at a time. Returns a list
    of ``(packed, metrics, evidence)`` in input order.
    """
    if isinstance(max_batch, bool) or not isinstance(max_batch, int) or max_batch < 1:
        raise ValueError("max_batch must be a positive integer")
    arguments = dict(bits=bits, seed=seed, sigma=sigma, device=device, codebook=codebook,
                     apply_out_scales=apply_out_scales, fitq_keep=fitq_keep, refit_scales=refit_scales,
                     plain_scales=plain_scales, fitq_input_scales=fitq_input_scales, rotation=rotation)
    marked = marked_codebook(codebook)
    size = max_batch if marked is not None and hasattr(marked, "quantize_many") else 1
    items, results = iter(items), []
    while True:
        chunk = list(itertools.islice(items, size))
        if not chunk:
            return results
        if len(chunk) == 1:
            weight, raw_hessian = chunk.pop()
            results.append(quantize_projection(weight, raw_hessian, **arguments))
            del weight, raw_hessian
            continue
        entries, staged, validated_hessians = [], [], {}
        raw_remaining: dict[int, int] = {}
        for _, rh in chunk:
            if isinstance(rh, dict):
                rid = id(rh)
                raw_remaining[rid] = raw_remaining.get(rid, 0) + 1
        deferred_checks: list[tuple[str, torch.Tensor]] = []
        while chunk:
            weight, raw_hessian = chunk.pop(0)
            working, raw, args, *meta = _projection_inputs(
                weight, raw_hessian, **arguments, _validated_hessians=validated_hessians,
                _raw_remaining=raw_remaining, _deferred_checks=deferred_checks)
            entries.append((working, raw, args))
            staged.append((args, *meta))
            del weight, raw_hessian, working, raw
        validated_hessians.clear()
        if deferred_checks:
            flags = torch.stack([flag for _, flag in deferred_checks]).cpu().tolist()
            for (msg, _), ok in zip(deferred_checks, flags):
                if not ok:
                    raise ValueError(msg)
            deferred_checks.clear()
        # The quantizer clears ``entries`` as it takes each one: no staged copy outlives its turn.
        quantized = _quantizer().quantize_exl3_many(entries, return_weight_q=False, max_batch=size)
        for index, (_, _, packed) in enumerate(quantized):
            args, shape, count, identity_rows = staged[index]
            staged[index] = quantized[index] = None
            results.append(_projection_outputs(packed, args, shape, count, identity_rows, bits=bits, codebook=codebook))
            del packed, args
        del entries, staged, quantized


reconstruct_projection = reconstruct_core_projection
validate_projection = validate_core_tensors


class GlmBF16Source:
    """Owned tensor reads with one active shard and deferred native experts."""
    def __init__(self, snapshot):
        self.snapshot = Path(snapshot).resolve()
        self.config = json.loads((self.snapshot / "config.json").read_text())
        self.index = json.loads((self.snapshot / "model.safetensors.index.json").read_text())
        self.weight_map = self.index["weight_map"]
        if self.config.get("model_type") != "glm_moe_dsa" or self.config.get("quantization_config"):
            raise ValueError("expected a native BF16 GLM MLA/DSA checkpoint")
        self._reader = self._reader_context = self._reader_shard = None

    def close(self):
        context = self._reader_context
        self._reader = self._reader_context = self._reader_shard = None
        if context is not None:
            context.__exit__(None, None, None)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _active_reader(self, name):
        from safetensors import safe_open
        shard = self.weight_map[name]
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("checkpoint shard must be a local safetensors basename")
        if shard != self._reader_shard:
            self.close()
            self._reader_context = safe_open(str(self.snapshot / shard), framework="pt", device="cpu")
            self._reader = self._reader_context.__enter__()
            self._reader_shard = shard
        return self._reader

    def tensor(self, name, device="cpu"):
        # Never hand a file mapping directly to CUDA. The synchronous copy
        # retains at most one matrix's owned CPU transfer buffer.
        owned = self._active_reader(name).get_tensor(name).clone()
        return owned.to(device=device)

    def tensor_header(self, name):
        value = self._active_reader(name).get_slice(name)
        return value.get_dtype(), value.get_shape()

    def native_config(self):
        from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
        config = GlmMoeDsaConfig.from_dict(self.config)
        config._attn_implementation = "sdpa"
        config._experts_implementation = "eager"
        config.use_cache = False
        return config

    @torch.no_grad()
    def materialize_block(self, block, layer, device="cuda:0", *, include_experts=False):
        """Load only this native block's state; extra MTP leaves stay with its adapter."""
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ValueError("invalid source layer index")
        prefix = f"model.layers.{layer}."
        state = block.state_dict()
        assignments = []
        for key, value in state.items():
            if key.startswith("mlp.experts.") or not value.is_meta:
                continue
            name = prefix + key
            assignments.append((self.weight_map[name], name, key))
        try:
            for _, name, key in sorted(assignments):
                tensor = self.tensor(name, device)
                if tensor.shape != state[key].shape:
                    raise ValueError(f"native state shape differs: {name}")
                if key.endswith("e_score_correction_bias"):
                    if tensor.dtype != torch.float32:
                        raise ValueError("native router correction bias must remain FP32")
                elif tensor.dtype != torch.bfloat16:
                    raise ValueError(f"native GLM state must be BF16: {name}")
                if key == "self_attn.indexer.weights_proj.weight":
                    tensor = tensor.float()
                parent, _, leaf = key.rpartition(".")
                module = block.get_submodule(parent) if parent else block
                if leaf in module._buffers:
                    module._buffers[leaf] = tensor
                else:
                    module._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
            block.layer_idx = layer
            if hasattr(block.mlp, "gate"):
                bind_sigmoid_grouped_router_recovery(block.mlp.gate)
            if include_experts and hasattr(block.mlp, "experts"):
                self.materialize_routed_experts(block, layer=layer, device=device)
            for key, value in (*block.named_parameters(), *block.named_buffers()):
                if value.is_meta and (include_experts or not key.startswith("mlp.experts.")):
                    raise ValueError(f"native GLM state remains meta: {key}")
        finally:
            self.close()
        return block.eval()

    @torch.no_grad()
    def load_block(self, layer, device="cuda:0", *, include_experts=False):
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaDecoderLayer
        config = self.native_config()
        if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < config.num_hidden_layers:
            raise ValueError("layer outside native GLM target schedule")
        with torch.device("meta"):
            block = GlmMoeDsaDecoderLayer(config, layer)
        return self.materialize_block(block, layer, device=device, include_experts=include_experts)

    @torch.no_grad()
    def materialize_routed_experts(self, block, layer=None, device="cuda:0"):
        if getattr(block, "_gptqmodel_glm5_experts_complete", False):
            return block
        layer = getattr(block, "layer_idx", None) if layer is None else layer
        if not isinstance(layer, int) or isinstance(layer, bool) or layer < 0:
            raise ValueError("routed materialization requires a source layer index")
        experts = block.mlp.experts
        expected = {"gate_up_proj", "down_proj"}
        if set(experts.state_dict()) != expected:
            raise ValueError("native GLM expert storage differs")
        shapes = {key: tuple(value.shape) for key, value in experts.state_dict().items()}
        count, doubled_inter, width = shapes["gate_up_proj"]
        inter = doubled_inter // 2
        if doubled_inter % 2 or shapes["down_proj"] != (count, width, inter):
            raise ValueError("native fused expert geometry differs")
        block._gptqmodel_glm5_experts_complete = False
        experts.gate_up_proj = nn.Parameter(torch.empty(shapes["gate_up_proj"], dtype=torch.bfloat16,
            device=device), requires_grad=False)
        experts.down_proj = nn.Parameter(torch.empty(shapes["down_proj"], dtype=torch.bfloat16,
            device=device), requires_grad=False)
        prefix = f"model.layers.{layer}.mlp.experts."
        assignments = []
        for expert in range(count):
            for part in ("gate_proj", "up_proj", "down_proj"):
                name = f"{prefix}{expert}.{part}.weight"
                assignments.append((self.weight_map[name], name, expert, part))
        try:
            for _, name, expert, part in sorted(assignments):
                if part == "down_proj":
                    target = experts.down_proj[expert]
                else:
                    start = 0 if part == "gate_proj" else inter
                    target = experts.gate_up_proj[expert, start:start+inter]
                tensor = self.tensor(name)
                if tensor.dtype != torch.bfloat16 or tensor.shape != target.shape:
                    raise ValueError(f"source expert geometry or dtype differs: {name}")
                target.copy_(tensor)
            block._gptqmodel_glm5_experts_complete = True
        finally:
            self.close()
        return block

    def rotary(self, device="cuda:0"):
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaRotaryEmbedding
        return GlmMoeDsaRotaryEmbedding(self.native_config()).to(device)


@torch.inference_mode()
def prepare_context(hidden, rotary, prev_topk=None, *, position_ids=None, attention_mask=None):
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or min(hidden.shape) <= 0:
        raise ValueError("GLM context requires nonempty [batch,sequence,hidden] state")
    batch, length, _ = hidden.shape
    if position_ids is None:
        position_ids = torch.arange(length, device=hidden.device).unsqueeze(0)
    if (not isinstance(position_ids, torch.Tensor) or position_ids.dtype != torch.int64
            or tuple(position_ids.shape) not in ((1, length), (batch, length))
            or bool((position_ids < 0).any())):
        raise ValueError("invalid explicit GLM position IDs")
    position_ids = position_ids.to(hidden.device)
    if attention_mask is None:
        attention_mask = torch.ones((1, 1, length, length), device=hidden.device, dtype=torch.bool).tril()
    if (not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 4
            or attention_mask.shape[0] not in (1, batch)
            or tuple(attention_mask.shape[1:]) != (1, length, length)
            or not (attention_mask.dtype == torch.bool or attention_mask.is_floating_point())):
        raise ValueError("invalid explicit GLM causal mask")
    if prev_topk is not None:
        if (not isinstance(prev_topk, torch.Tensor) or prev_topk.ndim != 3
                or tuple(prev_topk.shape[:2]) != (batch, length)
                or prev_topk.dtype not in (torch.int32, torch.int64)):
            raise ValueError("invalid exact shared DSA top-k state")
        prev_topk = prev_topk.to(hidden.device)
    return {"attention_mask": attention_mask.to(hidden.device), "position_ids": position_ids,
                "position_embeddings": rotary(hidden, position_ids), "prev_topk_indices": prev_topk}


@torch.inference_mode()
def attention_inputs(block, hidden):
    return block.input_layernorm(hidden)


attention_entry = attention_inputs


@torch.inference_mode()
def attention_forward(block, normalized, context):
    output, _, topk = block.self_attn(normalized, past_key_values=None, **context)
    return output, topk


@torch.inference_mode()
def attention_finish(block, residual, attention_output):
    residual = residual + attention_output
    return residual, block.post_attention_layernorm(residual)


@torch.inference_mode()
def shared_down_input(shared, hidden):
    return shared.act_fn(shared.gate_proj(hidden)) * shared.up_proj(hidden)


@torch.inference_mode()
def router_choices(moe, hidden, *, rank_max=16):
    logits, weights, selected = moe.gate(hidden)
    if (selected.dtype != torch.int64 or selected.ndim != 2 or selected.shape != weights.shape
            or selected.shape[1] != 8):
        raise ValueError("GLM production recovery requires native top-8 router output")
    if not isinstance(rank_max, int) or isinstance(rank_max, bool) or rank_max != 16:
        raise ValueError("GLM recovery requires corrected router ranks 9 through 16")
    bind_sigmoid_grouped_router_recovery(moe.gate)
    _, ranked = learned_router_ranked_choices(moe.gate, logits, rank_max=rank_max,
                                               selected_indices=selected)
    return selected, weights, ranked[:, 8:16]


@torch.inference_mode()
def complete_moe(residual, normalized, moe):
    """Native BF16 expert reduction, shared add, then the outer residual add."""
    _, weights, selected = moe.gate(normalized)
    shape = normalized.shape
    routed = moe.experts(normalized.reshape(-1, shape[-1]), selected, weights).view(shape)
    return residual + (routed + moe.shared_experts(normalized))


__all__ = ["GlmBF16Source", "DenseRawHessian", "capture_linear_input", "quantize_projection",
           "quantize_projections", "fitq_input_scales", "reconstruct_projection", "validate_projection", "prepare_context", "attention_inputs",
           "attention_entry", "attention_forward", "attention_finish", "shared_down_input",
           "router_choices", "complete_moe"]
