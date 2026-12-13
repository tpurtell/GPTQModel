# SPDX-License-Identifier: Apache-2.0
"""EXL3Config.refit_scales: off by default, absent from metadata unless set, carried to every quantizer entry."""

from types import SimpleNamespace

import pytest

from gptqmodel.looper.exllamav3_processor import EXL3Processor
from gptqmodel.quantization.config import EXL3Config
from gptqmodel.utils import exl3_remote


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
