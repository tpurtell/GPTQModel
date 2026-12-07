# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""EXL3 codebook registry: interface contracts and packed-byte identity.

The goldens in ``tests/data/exl3_codebooks`` were generated on the commit
before the registry (``f671640ce``), where the codebook was selected with the
``mcg`` / ``mul1`` booleans, by running :func:`run_case` there. They are keyed
by GPU compute capability because the Hessian factorization is not bit-stable
across architectures. Regenerate after an intended numeric change with::

    python tests/kernels/test_exl3_codebook_registry.py --write
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch


GOLDEN_DIR = Path(__file__).resolve().parent.parent / "data" / "exl3_codebooks"

# (codebook, bits). Two LDLQ spans (in = 256) so the cross-span feedback runs.
CASES = [("3inst", 4), ("mcg", 4), ("mcg", 6), ("mul1", 4), ("mul1", 6)]
IN_FEATURES, OUT_FEATURES, HESSIAN_ROWS = 256, 128, 1024


def case_id(codebook: str, bits: int) -> str:
    return f"{codebook}-k{bits}"


def host_class() -> str:
    major, minor = torch.cuda.get_device_capability(0)
    return f"sm{major}{minor}"


def build_case(codebook: str, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A fixed weight ``[in, out]`` and raw Hessian ``X^T X`` with correlated,
    unevenly scaled inputs, built on the CPU so every host sees the same bytes."""

    generator = torch.Generator().manual_seed(449_000 + 97 * bits + sum(codebook.encode()))
    weight = torch.randn((IN_FEATURES, OUT_FEATURES), generator=generator, dtype=torch.float32) * 0.05
    mix = torch.randn((IN_FEATURES, IN_FEATURES), generator=generator, dtype=torch.float32)
    mix = torch.eye(IN_FEATURES) + 0.15 * mix
    gain = torch.linspace(0.25, 2.0, IN_FEATURES)
    rows = torch.randn((HESSIAN_ROWS, IN_FEATURES), generator=generator, dtype=torch.float32) @ mix * gain
    return weight, rows.T @ rows


def quant_args_for(codebook: str, bits: int, device: torch.device) -> dict:
    return {
        "K": bits,
        "devices": [device],
        "apply_out_scales": None,
        "sigma_reg": 0.025,
        "seed": 787,
        "codebook": codebook,
    }


def _sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run_case(quantize, codebook: str, bits: int, quant_args: dict):
    """Quantize one case and decode it back. Returns the packed tensors (CPU)
    and a record of their SHA256s, the decode's SHA256 and the scale choices."""

    device = torch.device("cuda:0")
    weight, hessian = build_case(codebook, bits)
    h_data = {"H": hessian.to(device), "count": HESSIAN_ROWS, "finalized": False}
    weight_q, _, packed = quantize.quantize_exl3(weight.to(device), h_data, quant_args, True)
    packed = {name: tensor.detach().cpu().contiguous() for name, tensor in packed.items()}
    decoded = quantize.reconstruct_exl3_tensors(packed, device=device, dtype=torch.float16)
    whole = hashlib.sha256()
    for name in sorted(packed):
        whole.update(name.encode())
        whole.update(packed[name].numpy().tobytes())
    record = {
        "tensors": {
            name: {"sha256": _sha256(tensor), "dtype": str(tensor.dtype), "shape": list(tensor.shape)}
            for name, tensor in sorted(packed.items())
        },
        "packed_sha256": whole.hexdigest(),
        "weight_q_sha256": _sha256(weight_q),
        "reconstruct_fp16_sha256": _sha256(decoded),
        "apply_out_scales": bool(quant_args["apply_out_scales"]),
        "g_scale": float(quant_args["g_scale"]).hex(),
    }
    return packed, record


def golden_paths(cls: str) -> tuple[Path, Path]:
    return GOLDEN_DIR / f"{cls}.json", GOLDEN_DIR / f"{cls}.safetensors"


def flatten(case: str, packed: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {f"{case}.{name}": tensor for name, tensor in packed.items()}


# ----------------------------------------------------------------- interface (CPU)
def _codebooks():
    from gptqmodel.exllamav3.modules.quant.exl3_lib import codebooks

    return codebooks


def test_builtin_codebooks_and_markers():
    cb = _codebooks()
    assert cb.codebook_names() == ("3inst", "mcg", "mul1")
    assert cb.codebook_tensor_suffixes() == ("mcg", "mul1")
    assert cb.get_codebook("3inst").marker(4) is None
    assert cb.get_codebook("mcg").marker(4) == ("mcg", 0xCBAC1FED)
    assert cb.get_codebook("mul1").marker(6) == ("mul1", 0x83DCD12D)
    for name in cb.codebook_names():
        codebook = cb.get_codebook(name)
        assert codebook.code(4) == name
        assert [bits for bits in range(0, 10) if codebook.supports(bits)] == list(range(1, 9))
        assert not codebook.supports(True)
        assert codebook.scales(torch.zeros(16, 16), 4) == cb.ScalePlan(out_scales=None, global_scale_search=True)
        assert codebook.extra_tensors({}) == {}
    marker = cb.get_codebook("mul1").marker_tensors(4)["mul1"]
    assert marker.dtype == torch.int32 and marker.shape == ()
    assert int(marker.view(torch.uint32)) == 0x83DCD12D
    assert cb.get_codebook("3inst").marker_tensors(4) == {}


def test_lookup_by_quant_args_requires_a_registered_codebook():
    cb = _codebooks()
    assert cb.codebook_for_quant_args({"K": 4, "codebook": "mul1"}) is cb.get_codebook("mul1")
    for quant_args in ({"K": 4}, {"K": 4, "mcg": True}, {"K": 4, "mul1": True}):
        with pytest.raises(ValueError, match="must name a codebook"):
            cb.codebook_for_quant_args(quant_args)
    for name in ("fitq_t4", "MCG", True, None):
        with pytest.raises(ValueError, match="unknown EXL3 codebook"):
            cb.codebook_for_quant_args({"K": 4, "codebook": name})


def test_lookup_by_packed_tensor_names():
    cb = _codebooks()
    base = {"trellis", "suh", "svh"}
    assert cb.codebook_for_tensors(base).name == "3inst"
    assert cb.codebook_for_tensors(base | {"mcg"}).name == "mcg"
    assert cb.codebook_for_tensors(base | {"mul1"}).name == "mul1"
    with pytest.raises(ValueError, match="more than one codebook marker"):
        cb.codebook_for_tensors(base | {"mcg", "mul1"})


def test_register_rejects_name_marker_and_suffix_clashes():
    cb = _codebooks()

    class Probe(cb.Codebook):
        def __init__(self, name, marker_suffix, extra=()):
            self.name, self.marker_suffix, self.extra_suffixes = name, marker_suffix, extra

    before = cb.codebook_names()
    for probe in (
        Probe("mcg", "probe"),            # name taken
        Probe("probe", "mul1"),           # marker taken
        Probe("probe", None),             # a second unmarked codebook
        Probe("probe", "probe", ("suh",)),  # reuses a base tensor suffix
        Probe("probe", "probe", ("mcg",)),  # reuses another codebook's suffix
        Probe("", "probe"),
        Probe("probe", "probe", ("probe",)),              # its own marker listed as an extra tensor
        Probe("probe", "probe", ("probe_a", "probe_a")),  # an extra tensor listed twice
    ):
        with pytest.raises(ValueError):
            cb.register(probe)
    assert cb.codebook_names() == before


def test_plugin_codebook_owns_quantize_reconstruct_and_extra_tensors(monkeypatch):
    """A codebook with its own encoder (the FITQ shape: per-width code names, an
    extra tensor, a marker that carries K) plugs in without touching the
    quantizer, the processor's packed-name lists or the config validation."""

    cb = _codebooks()
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize
    from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks import registry
    from gptqmodel.quantization.config import EXL3Config

    calls = []

    class Split(cb.Codebook):
        name = "probe_split"
        marker_suffix = "probe_split"
        extra_suffixes = ("probe_srow",)

        def supports(self, bits):
            return bits in (4, 6, 8)

        def code(self, bits):
            return {4: "probe_t4", 6: "probe_t6", 8: "probe_plain8"}[bits]

        def marker(self, bits):
            return (self.marker_suffix, bits)

        def quantize(self, weight, H_data, quant_args, return_weight_q, **kwargs):
            calls.append(("quantize", quant_args["K"], sorted(kwargs)))
            packed = {"trellis": weight, **self.marker_tensors(quant_args["K"])}
            return None, 0.0, packed

        def reconstruct(self, tensors, *, device, dtype=torch.float32):
            calls.append(("reconstruct", str(device), dtype))
            return tensors["trellis"]

    monkeypatch.setattr(registry, "_CODEBOOKS", dict(registry._CODEBOOKS))
    split = cb.register(Split())
    assert cb.codebook_tensor_suffixes() == ("mcg", "mul1", "probe_split", "probe_srow")
    assert EXL3Config(bits=4, codebook="probe_split").codebook == "probe_split"

    monkeypatch.setattr(quantize, "exl3_cpu_offload_scratch_bytes", lambda *a, **kw: 0)
    monkeypatch.setattr(quantize, "get_quant_stream", lambda device: torch.cuda.current_stream(device))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: _FakeStream())
    weight = torch.zeros(16, 16)
    args = {"K": 6, "devices": ["cpu"], "codebook": "probe_split"}
    _, _, packed = quantize.quantize_exl3(weight, {}, args, False)
    assert int(packed["probe_split"]) == 6 and split.code(6) == "probe_t6"
    assert calls == [("quantize", 6, ["progress_str", "save_reg", "swap_to_device", "verbose"])]
    with pytest.raises(ValueError, match="does not support K=5"):
        quantize.quantize_exl3(weight, {}, {**args, "K": 5}, False)

    tensors = {"trellis": weight, "suh": weight, "svh": weight, "probe_split": packed["probe_split"]}
    assert quantize.reconstruct_exl3_tensors(tensors, device="cpu") is weight
    assert calls[-1] == ("reconstruct", "cpu", torch.float32)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("requested", [None, False, True])
@pytest.mark.parametrize("zero_weight", [False, True])
@pytest.mark.parametrize("q_fallback", [False, True])
def test_fixed_out_scale_policy_wins_on_every_regularize_path(fixed, requested, zero_weight, q_fallback):
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import regularize

    def run(fixed_out_scales):
        weight = torch.zeros(128, 128) if zero_weight else torch.randn(
            (128, 128), generator=torch.Generator().manual_seed(449)
        )
        applied, _, _, _, _, sv = regularize(
            weight, torch.ones(128, 1), torch.ones(1, 128), {"apply_out_scales": requested}, False,
            torch.ones(128), None, skip_g_scale=True, q_fallback=q_fallback, fixed_out_scales=fixed_out_scales,
        )
        return applied, sv

    applied, sv = run(fixed)
    assert applied is fixed
    if not fixed and not zero_weight:
        assert bool((sv.abs() == 1).all())  # signs only: no per-output scale was folded in

    # Without a fixed policy the established rules stand, including the all-zero one.
    applied, _ = run(None)
    if zero_weight and requested is not None:
        assert applied is True
    elif q_fallback:
        assert applied is bool(requested)
    elif requested is not None:
        assert applied is requested


def test_wrappers_resolve_buffer_names_from_the_registry_when_built(monkeypatch):
    """A codebook registered after the wrapper modules were imported is seen by
    config validation, by the processor's packed names and by a wrapper built
    afterwards, which keeps and exports the plugin's marker and extra tensor."""

    cb = _codebooks()
    from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks import registry
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear, exl3_buffer_names
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    class Late(cb.Codebook):
        name = "probe_late"
        marker_suffix = "probe_late"
        extra_suffixes = ("probe_late_srow",)

    tensors = {
        "trellis": torch.zeros((8, 8, 64), dtype=torch.int16),
        "suh": torch.ones(128, dtype=torch.float16),
        "svh": torch.ones(128, dtype=torch.float16),
        "probe_late": torch.tensor(4, dtype=torch.int32),
        "probe_late_srow": torch.ones(128, dtype=torch.float16),
    }
    before = ExllamaV3TorchLinear(in_features=128, out_features=128, name="proj", tensors=tensors)
    assert "probe_late" not in before._exl3_buffer_names

    monkeypatch.setattr(registry, "_CODEBOOKS", dict(registry._CODEBOOKS))
    cb.register(Late())
    assert exl3_buffer_names()[-2:] == ("probe_late", "probe_late_srow")
    assert before._exl3_buffer_names == ("trellis", "suh", "svh", "su", "sv", "bias", "mcg", "mul1")

    for wrapper in (ExllamaV3TorchLinear, ExllamaV3Linear):
        module = wrapper(in_features=128, out_features=128, name="proj", tensors=tensors)
        assert module._exl3_buffer_names == exl3_buffer_names()
        assert module.probe_late is tensors["probe_late"] and module.probe_late_srow is tensors["probe_late_srow"]
        assert {"probe_late", "probe_late_srow"} <= set(module.state_dict())
        stored = module.tensor_storage_entry()["stored_tensors"]
        assert stored["proj.probe_late"] == {"shape": [], "torch_dtype": "int32"}
        assert stored["proj.probe_late_srow"] == {"shape": [128], "torch_dtype": "float16"}

        rebuilt = wrapper(
            in_features=128, out_features=128, name="proj", tensor_storage={"stored_tensors": stored}
        )
        assert rebuilt.probe_late.shape == () and rebuilt.probe_late_srow.shape == (128,)


class _FakeStream:
    def wait_stream(self, other):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __eq__(self, other):
        return isinstance(other, _FakeStream)

    def __hash__(self):
        return 0


def test_config_rejects_unregistered_codebook():
    from gptqmodel.quantization.config import EXL3Config

    with pytest.raises(ValueError, match="`3inst`, `mcg`, `mul1`"):
        EXL3Config(bits=4, codebook="fitq_t4")


# ------------------------------------------------------------- byte identity (GPU)
def _quantize_module():
    if not torch.cuda.is_available():
        pytest.skip("EXL3 packed-byte identity requires CUDA/HIP.")
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize

    return quantize


def _golden():
    from safetensors.torch import load_file

    json_path, tensor_path = golden_paths(host_class())
    if not json_path.exists():
        pytest.skip(f"no EXL3 codebook goldens for {host_class()} ({torch.cuda.get_device_name(0)})")
    return json.loads(json_path.read_text()), load_file(str(tensor_path))


@pytest.mark.parametrize("codebook,bits", CASES, ids=[case_id(*case) for case in CASES])
def test_packed_bytes_match_pre_registry_goldens(codebook, bits):
    quantize = _quantize_module()
    golden, golden_tensors = _golden()
    expected = golden["cases"][case_id(codebook, bits)]

    quant_args = quant_args_for(codebook, bits, torch.device("cuda:0"))
    packed, record = run_case(quantize, codebook, bits, quant_args)

    marker = {"3inst": set(), "mcg": {"mcg"}, "mul1": {"mul1"}}[codebook]
    assert set(packed) == {"trellis", "suh", "svh"} | marker
    assert list(packed) == ["suh", "svh", "trellis", *marker]
    for name, tensor in packed.items():
        reference = golden_tensors[f"{case_id(codebook, bits)}.{name}"]
        assert tensor.dtype == reference.dtype and tensor.shape == reference.shape, name
        differing = int((tensor.view(torch.uint8) != reference.view(torch.uint8)).sum()) if tensor.ndim else int(
            tensor.item() != reference.item()
        )
        assert differing == 0, f"{name}: {differing} packed bytes differ from the pre-registry golden"
    assert record == expected


def test_quantize_tiles_matches_the_kernel_for_each_codebook():
    quantize = _quantize_module()
    from gptqmodel.exllamav3.ext import exllamav3_ext

    device = torch.device("cuda:0")
    tiles = torch.randn((48, 256), generator=torch.Generator().manual_seed(449), dtype=torch.float32).to(device)
    for (codebook, mcg, mul1) in (("3inst", False, False), ("mcg", True, False), ("mul1", False, True)):
        for bits in (2, 4, 6):
            values, indices = quantize.quantize_tiles(tiles, {"K": bits, "codebook": codebook})
            ref_values = torch.empty_like(tiles)
            ref_indices = torch.empty_like(tiles, dtype=torch.short)
            costs, edges = quantize._allocate_temp_buffers(device, bits, tiles.shape[0])
            exllamav3_ext.quantize_tiles(tiles, ref_values, ref_indices, costs, edges, bits, mcg, mul1)
            assert torch.equal(values, ref_values) and torch.equal(indices, ref_indices), (codebook, bits)


def write_goldens() -> None:
    from safetensors.torch import save_file

    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize

    cases, tensors = {}, {}
    for codebook, bits in CASES:
        packed, record = run_case(quantize, codebook, bits, quant_args_for(codebook, bits, torch.device("cuda:0")))
        cases[case_id(codebook, bits)] = record
        tensors.update(flatten(case_id(codebook, bits), packed))
    json_path, tensor_path = golden_paths(host_class())
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(tensor_path))
    json_path.write_text(json.dumps({"host_class": host_class(), "cases": cases}, indent=2, sort_keys=True) + "\n")
    print(f"wrote {json_path} and {tensor_path}")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit("usage: test_exl3_codebook_registry.py --write")
    write_goldens()
