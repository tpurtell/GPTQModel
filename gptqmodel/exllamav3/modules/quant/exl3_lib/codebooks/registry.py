# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Name -> codebook registry and the two lookups the quantizer uses."""

from __future__ import annotations

from typing import Iterable

from .base import Codebook


_CODEBOOKS: dict[str, Codebook] = {}


def register(codebook: Codebook) -> Codebook:
    """Add a codebook. Names and marker suffixes are unique, and exactly one
    codebook may have no marker (a packed set without a marker decodes as it)."""

    name = codebook.name
    if not isinstance(name, str) or not name:
        raise ValueError("EXL3 codebook needs a non-empty name")
    if name in _CODEBOOKS:
        raise ValueError(f"EXL3 codebook `{name}` is already registered")
    own = _suffixes(codebook)
    if len(set(own)) != len(own):
        raise ValueError(f"EXL3 codebook `{name}` lists a tensor suffix twice: {sorted(own)}")
    taken = {"trellis", "suh", "svh", "su", "sv", "bias"}
    for other in _CODEBOOKS.values():
        if other.marker_suffix == codebook.marker_suffix:
            raise ValueError(
                f"EXL3 codebooks `{other.name}` and `{name}` share the marker `{codebook.marker_suffix}`"
            )
        taken.update(_suffixes(other))
    clash = taken.intersection(own)
    if clash:
        raise ValueError(f"EXL3 codebook `{name}` reuses tensor suffixes {sorted(clash)}")
    _CODEBOOKS[name] = codebook
    return codebook


def _suffixes(codebook: Codebook) -> tuple[str, ...]:
    marker = () if codebook.marker_suffix is None else (codebook.marker_suffix,)
    return marker + tuple(codebook.extra_suffixes)


def codebook_names() -> tuple[str, ...]:
    """Registered names, in registration order."""
    return tuple(_CODEBOOKS)


def get_codebook(name: str) -> Codebook:
    codebook = _CODEBOOKS.get(name) if isinstance(name, str) else None
    if codebook is None:
        raise ValueError(f"unknown EXL3 codebook {name!r}; registered: {', '.join(_CODEBOOKS)}")
    return codebook


def codebook_tensor_suffixes() -> tuple[str, ...]:
    """Every marker and extra tensor suffix a packed set may carry besides
    ``trellis`` / ``suh`` / ``svh``, in registration order."""
    return tuple(suffix for codebook in _CODEBOOKS.values() for suffix in _suffixes(codebook))


def codebook_for_quant_args(quant_args: dict) -> Codebook:
    """The codebook a quantizer call names in ``quant_args["codebook"]``."""
    if "codebook" not in quant_args:
        raise ValueError(
            f"EXL3 quant_args must name a codebook: codebook = one of {', '.join(_CODEBOOKS)}"
        )
    return get_codebook(quant_args["codebook"])


def codebook_for_tensors(names: Iterable[str]) -> Codebook:
    """The codebook that wrote a packed tensor set: the one whose marker or
    extra tensors the set carries. Any tensor a codebook owns selects it, so a
    set that lost its marker but kept an extra tensor reaches that codebook's
    own (fail-closed) checks instead of decoding as the unmarked codebook."""
    names = set(names)
    owners = [c for c in _CODEBOOKS.values() if names.intersection(_suffixes(c))]
    if len(owners) > 1:
        raise ValueError(
            "EXL3 packed tensors carry the tensors of more than one codebook: "
            + ", ".join(sorted(names.intersection(s for c in owners for s in _suffixes(c))))
        )
    if owners:
        return owners[0]
    for codebook in _CODEBOOKS.values():
        if codebook.marker_suffix is None:
            return codebook
    raise ValueError("EXL3 packed tensors carry no codebook marker")
