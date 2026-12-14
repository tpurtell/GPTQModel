# SPDX-License-Identifier: Apache-2.0
"""EXL3Config.refit_scales: off by default, absent from metadata unless set, carried to every quantizer entry."""

from types import SimpleNamespace

import pytest

from gptqmodel.looper.exllamav3_processor import EXL3Processor, clone_exllamav3_config_for_module
from gptqmodel.quantization.config import EXL3Config


def _args(config):
    processor = SimpleNamespace(_target_bits=lambda module, qcfg: 4)
    return EXL3Processor._build_quant_args(processor, None, config, "cpu")


def test_default_adds_no_key_anywhere():
    config = EXL3Config(bits=4)
    assert config.refit_scales == 0
    assert "refit_scales" not in config.to_dict() and "refit_scales" not in _args(config)


def test_set_value_reaches_metadata_and_the_quantizer():
    config = EXL3Config(bits=4, refit_scales=3)
    assert config.to_dict()["refit_scales"] == 3 and _args(config)["refit_scales"] == 3


@pytest.mark.parametrize("value", [-1, True, 1.5, "2"])
def test_invalid_values_are_rejected(value):
    with pytest.raises(ValueError, match="refit_scales"):
        EXL3Config(bits=4, refit_scales=value)


def test_a_dynamic_rule_turns_the_refit_on_for_its_modules_only():
    config = EXL3Config(bits=4, dynamic={r".*experts.*": {"bits": 2, "refit_scales": 2}})
    expert, core = (clone_exllamav3_config_for_module(config, f"model.layers.0.{name}")
                    for name in ("mlp.experts.0.down_proj", "self_attn.q_proj"))
    assert (expert.bits, expert.refit_scales, core.bits, core.refit_scales) == (2, 2, 4, 0)
    assert "refit_scales" not in _args(core) and _args(expert)["refit_scales"] == 2


def test_fitq_takes_no_refit_rounds():
    with pytest.raises(ValueError, match="FITQ always refits"):
        EXL3Config(bits=4, codebook="fitq", refit_scales=1)
    assert EXL3Config(bits=4, codebook="fitq").refit_scales == 0
