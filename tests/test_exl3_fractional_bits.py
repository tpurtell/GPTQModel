"""EXL3 fractional bit-width contract.

Standard EXL3 codebooks (``mcg``, ``3inst``) store an integer trellis depth
(``K``) per module, so ``EXL3Config`` rejects fractional widths rather than
silently flooring them. Half-rate trellis widths are admitted only where a
native format exists:

- ``mul1``: ``1.5``, ``2.5``, and ``3.5`` bpw (``24`` / ``40`` / ``56`` int16
  per 16x16 tile, alternating ``KA`` / ``KA+1`` steps with ``MASK = 0xAAAA``).
- ``fitq``: ``2.5`` (``fitq_q3k2p5``, ``40`` int16 per tile), ``3.5``
  (``fitq_q2k3p5``, ``56``), ``4.5`` (``fitq_q3k4p5``, ``72``) and ``5.5`` bpw (``fitq_q3k5p5``, ``88``).

All other fractional widths (e.g. ``2.25``, ``4.5``) and unsupported codebooks
stay fail-closed. A fractional *average* is expressed with per-module
``dynamic`` widths.
"""

import pytest

from gptqmodel.quantization.config import EXL3Config


@pytest.mark.parametrize("bits", [1.5, 2.5, 2.25, 3.5, 4.5, 7.75, "2.5"])
def test_fractional_bits_is_rejected(bits):
    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(bits=bits)


@pytest.mark.parametrize("codebook", ["mcg", "3inst"])
@pytest.mark.parametrize("bits", [1.5, 2.5, 3.5, 2.25, 4.5])
def test_fractional_bits_is_rejected_for_integer_only_codebooks(codebook, bits):
    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(bits=bits, codebook=codebook)


def test_the_error_names_the_width_that_would_have_been_used():
    with pytest.raises(ValueError) as excinfo:
        EXL3Config(bits=2.5)

    message = str(excinfo.value)
    # 2.5 used to floor to 2, so the message has to say what the request would
    # have silently become rather than only that it is invalid.
    assert "2.5" in message
    assert "2 bpw" in message
    assert "dynamic" in message


@pytest.mark.parametrize("bits", [1.5, 2.5, 3.5, "1.5", "2.5", "3.5"])
def test_mul1_half_rate_bits_is_accepted_and_preserved(bits):
    qc = EXL3Config(bits=bits, codebook="mul1")
    expected = float(bits)
    assert qc.bits == expected
    assert qc.codebook == "mul1"
    assert qc.to_dict()["bits"] == expected


@pytest.mark.parametrize("bits", [1.25, 2.25, 4.5, 5.5, 7.75])
def test_mul1_rejects_unsupported_fractional_bits(bits):
    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(bits=bits, codebook="mul1")


def test_fitq_accepts_its_fractional_codes_and_rejects_other_fractional_bits():
    for bits in (2.5, 3.5, 4.5, 5.5):
        qc = EXL3Config(bits=bits, codebook="fitq")
        assert qc.bits == bits
        assert qc.to_dict()["bits"] == bits
    for bad in (1.5, 2.25, 6.5):
        with pytest.raises(ValueError, match="not an integer trellis width"):
            EXL3Config(bits=bad, codebook="fitq")


def test_mul1_dynamic_and_head_bits_support_half_rate():
    qc = EXL3Config(
        bits=2.5,
        head_bits=3.5,
        codebook="mul1",
        dynamic={
            "model.layers.0.mlp.down_proj": {"bits": 1.5},
            "model.layers.1.mlp.down_proj": {"bits": 3},
        },
    )
    assert qc.bits == 2.5
    assert qc.head_bits == 3.5
    assert qc.dynamic_get("model.layers.0.mlp.down_proj", "bits") == 1.5
    assert qc.dynamic_get("model.layers.1.mlp.down_proj", "bits") == 3.0
    payload = qc.to_dict()
    assert payload["bits"] == 2.5
    assert payload["head_bits"] == 3.5


@pytest.mark.parametrize("bits", [1, 2, 2.0, 3.0, 4, 8])
def test_integer_bits_is_accepted(bits):
    qc = EXL3Config(bits=bits)

    assert qc.bits == float(bits)
    assert qc.runtime_bits == int(bits)


def test_fractional_head_bits_is_rejected():
    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(bits=3, head_bits=4.5)


def test_fractional_dynamic_width_is_rejected():
    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(
            bits=3,
            dynamic={"model.layers.0.mlp.down_proj": {"bits": 2.5}},
        )


def test_integer_dynamic_map_expresses_a_fractional_average():
    qc = EXL3Config(
        bits=4,
        dynamic={
            "model.layers.0.mlp.down_proj": {"bits": 2},
            "model.layers.1.mlp.down_proj": {"bits": 3},
        },
    )

    # The global field is only the fallback for modules the map does not name.
    assert qc.runtime_bits == 4
    assert qc.dynamic_get("model.layers.0.mlp.down_proj", "bits") == 2.0
    assert qc.dynamic_get("model.layers.1.mlp.down_proj", "bits") == 3.0
    assert qc.to_dict()["bits"] == 4.0
