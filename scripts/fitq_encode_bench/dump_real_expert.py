"""Dump the #443 pilot's real routed expert (GLM-5.3-Flash layer 23, expert 241 by default) as a bench fixture:
native bf16 weights + the exact raw Hessians the pilot fed the quantizer. Runs the pilot with every encode forced
to MUL1 (FITQ arms skipped) so it finishes in minutes; only the bits=4 calls (the routed expert) are dumped.

Provenance of the bench fixture real_expert_l23.safetensors (docs/fitq-encode-bench.md). Usage, on kakapo in the
#443 pilot environment (its .venv-pilot, PYTHONPATH with cuteafd quantization/ and pilot_fitq_layer.py):
    python dump_real_expert.py <out.safetensors> --snapshot <glmf bf16 layer-23 snapshot> --capture layer-23.safetensors
        --out <pilot json>
"""
import json, sys
from pathlib import Path
import torch
from safetensors.torch import save_file

out = Path(sys.argv.pop(1))
import pilot_fitq_layer as P

calls = []
_orig = P.fork_module


class Wrap:
    def __init__(self, m):
        self.m = m

    def quantize_projection(self, weight, raw, **kw):
        if kw.get("bits") == 4 and kw.get("codebook") == "mul1":
            calls.append(dict(weight=weight.detach().to("cpu", copy=True), H=raw["H"].detach().to("cpu", copy=True),
                              count=int(raw["count"]), identity_rows=int(raw.get("identity_rows", 0))))
        kw["codebook"] = "mul1"
        kw.pop("fitq_keep", None)
        return self.m.quantize_projection(weight, raw, **kw)

    def reconstruct_projection(self, packed, shape, **kw):
        kw["codebook"] = "mul1"
        return self.m.reconstruct_projection(packed, shape, **kw)

    def __getattr__(self, k):
        return getattr(self.m, k)


def fm(name):
    m = _orig(name)
    return Wrap(m) if name == "utils.glm5_core" else m


P.fork_module = fm
P.main()
assert len(calls) == 3, len(calls)
gate, up, down = calls
assert gate["H"].data_ptr() != 0 and torch.equal(gate["H"], up["H"])
tensors = {"gate_proj.weight": gate["weight"].contiguous(), "up_proj.weight": up["weight"].contiguous(),
           "down_proj.weight": down["weight"].contiguous(), "gate_up.H": gate["H"].contiguous(),
           "down.H": down["H"].contiguous()}
meta = {"source": "GLM-5.3-Flash bf16 layer 23 routed expert (#443 pilot, pilot_fitq_layer.py)",
        "gate_up.count": str(gate["count"]), "gate_up.identity_rows": str(gate["identity_rows"]),
        "down.count": str(down["count"]), "down.identity_rows": str(down["identity_rows"])}
save_file(tensors, str(out), metadata=meta)
print("wrote", out, {k: (list(v.shape), str(v.dtype)) for k, v in tensors.items()}, meta)
