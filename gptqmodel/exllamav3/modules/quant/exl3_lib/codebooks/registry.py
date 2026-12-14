# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Name -> codebook registry and the two lookups the quantizer uses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Iterable

import torch

from .base import Codebook


_CODEBOOKS: dict[str, Codebook] = {}


def _marker_values(codebook: Codebook) -> frozenset[int]:
    vals = getattr(codebook, "marker_values", None)
    if vals is None:
        return frozenset()
    return frozenset(int(v) for v in vals)


def register(codebook: Codebook) -> Codebook:
    """Add a codebook. Names are unique and at most one codebook may have no
    marker (a packed set without a marker decodes as it). Codebooks that share
    a non-None ``marker_suffix`` (and its extra suffixes) are allowed when both
    declare non-empty, pairwise-disjoint ``marker_values``."""

    name = codebook.name
    if not isinstance(name, str) or not name:
        raise ValueError("EXL3 codebook needs a non-empty name")
    if name in _CODEBOOKS:
        raise ValueError(f"EXL3 codebook `{name}` is already registered")
    own = _suffixes(codebook)
    if len(set(own)) != len(own):
        raise ValueError(f"EXL3 codebook `{name}` lists a tensor suffix twice: {sorted(own)}")
    base_reserved = {"trellis", "suh", "svh", "su", "sv", "bias"}
    if base_reserved.intersection(own):
        raise ValueError(
            f"EXL3 codebook `{name}` reuses tensor suffixes {sorted(base_reserved.intersection(own))}"
        )
    own_vals = _marker_values(codebook)
    taken_other_family = set(base_reserved)
    for other in _CODEBOOKS.values():
        if other.marker_suffix == codebook.marker_suffix:
            if codebook.marker_suffix is None:
                raise ValueError(
                    f"EXL3 codebooks `{other.name}` and `{name}` share the marker `{codebook.marker_suffix}`"
                )
            other_vals = _marker_values(other)
            if not own_vals or not other_vals:
                raise ValueError(
                    f"EXL3 codebooks `{other.name}` and `{name}` share the marker `{codebook.marker_suffix}`"
                )
            overlap = own_vals.intersection(other_vals)
            if overlap:
                raise ValueError(
                    f"EXL3 codebooks `{other.name}` and `{name}` share marker `{codebook.marker_suffix}` "
                    f"code ids {sorted(overlap)}"
                )
            if tuple(other.extra_suffixes) != tuple(codebook.extra_suffixes):
                raise ValueError(
                    f"EXL3 codebooks `{other.name}` and `{name}` share marker `{codebook.marker_suffix}` "
                    f"with different extra suffixes"
                )
        else:
            taken_other_family.update(_suffixes(other))
    clash = taken_other_family.intersection(own)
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
    ``trellis`` / ``suh`` / ``svh``, in registration order (deduplicated)."""
    return tuple(dict.fromkeys(suffix for codebook in _CODEBOOKS.values() for suffix in _suffixes(codebook)))


def codebook_for_quant_args(quant_args: dict) -> Codebook:
    """The codebook a quantizer call names in ``quant_args["codebook"]``."""
    if "codebook" not in quant_args:
        raise ValueError(
            f"EXL3 quant_args must name a codebook: codebook = one of {', '.join(_CODEBOOKS)}"
        )
    return get_codebook(quant_args["codebook"])


def _select_shared_marker_owner(owners: list[Codebook], tensors: Mapping) -> Codebook:
    """The owner of a stored marker value among codebooks that share its suffix. A marker that is not stored as
    one materialized int32 (metadata only) cannot name its writer: the family's first codebook stands for it, and
    the family's own validator decides what the tensors are."""
    marker = tensors.get(owners[0].marker_suffix)
    if (
        not isinstance(marker, torch.Tensor)
        or marker.device.type == "meta"
        or marker.numel() != 1
        or marker.dtype != torch.int32
    ):
        return owners[0]
    value = int(marker.reshape(()).item())
    for owner in owners:
        if value in _marker_values(owner):
            return owner
    raise ValueError(
        f"no EXL3 codebook claims `{owners[0].marker_suffix}` marker value {value} "
        f"({', '.join(f'{o.name}: {sorted(_marker_values(o))}' for o in owners)})"
    )


def codebook_for_tensors(names: Iterable[str]) -> Codebook:
    """The codebook that wrote a packed tensor set: the one whose marker or
    extra tensors the set carries. Any tensor a codebook owns selects it, so a
    set that lost its marker but kept an extra tensor reaches that codebook's
    own (fail-closed) checks instead of decoding as the unmarked codebook.

    When several codebooks share a ``marker_suffix`` (disjoint marker values),
    pass the tensors as a mapping: the stored marker value selects the writer.
    A name-only lookup (or a metadata-only marker) resolves to the family's
    first codebook."""
    tensor_map = names if isinstance(names, Mapping) else None
    key_set = set(names.keys()) if tensor_map is not None else set(names)
    owners = [c for c in _CODEBOOKS.values() if key_set.intersection(_suffixes(c))]
    families = {c.marker_suffix for c in owners}
    if len(families) > 1:
        raise ValueError(
            "EXL3 packed tensors carry the tensors of more than one codebook: "
            + ", ".join(sorted(key_set.intersection(s for c in owners for s in _suffixes(c))))
        )
    if len(owners) == 1:
        return owners[0]
    if len(owners) > 1:
        if tensor_map is not None:
            return _select_shared_marker_owner(owners, tensor_map)
        return owners[0]
    for codebook in _CODEBOOKS.values():
        if codebook.marker_suffix is None:
            return codebook
    raise ValueError("EXL3 packed tensors carry no codebook marker")
