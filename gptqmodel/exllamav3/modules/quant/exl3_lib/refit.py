# SPDX-License-Identifier: Apache-2.0

"""Post-LDLQ refit of the serialized EXL3 channel scales (``suh`` / ``svh``).

After block LDLQ the trellis codes are fixed. The dequantized matrix is

    W_hat = diag(su) Q_k Wq Q_n diag(sv)

so for fixed codes the input scales ``su`` and output scales ``sv`` are free
parameters of a bilinear least-squares problem under the calibration Hessian.
This module refits them, alternating:

* ``sv`` given ``su``: every output column is an independent 1-D quadratic,
  solved in closed form and clipped to the trust interval (exact).
* ``su`` given ``sv``: a multiplicative update ``su * (1 + d)`` solves the
  SPD Schur-product system ``((Q Q^T) o G + lam I) d = rowsum(Q o G X)``
  (``Q`` the current reconstruction, ``X`` its error, ``G`` the undamped
  Hessian) with ``torch.linalg.cholesky_ex``; an exact 1-D line search on the
  undamped quadratic along ``d`` then picks the step, limited to the trust
  interval.

Every candidate is rounded to what is serialized: an exact power-of-two shift
moves magnitude between ``su`` and ``sv`` when FP16 would otherwise
overflow or go subnormal, then both are cast to FP16. A candidate is kept only
when its error under the undamped Hessian, evaluated on those FP16 values in
FP64, is strictly lower than the best kept so far, starting from the plain
FP16 cast that is serialized without a refit. The stored FP32 Hessian can leave
the undamped one slightly indefinite, so an error below zero is round-off, not
a fit: such a candidate is never kept. The packed format and inference are
unchanged.

Coordinates. The finished EXL3 Hessian is ``H_t = Q_k (S H S + r I) Q_k``
with ``S = diag(su / rms(su))`` and ``r`` the diagonal regularizer; the
undamped Hessian of the dequantized error is ``G = Q_k H_t Q_k - r I`` in
the ``S``-scaled input basis. With ``rho = su_new / su`` and ``s = sv_new``
the error is ``X = E0 + Y0 o (1 sv^T - rho s^T)``, ``E0 = Q_k (W_r - Wq) Q_n
diag(sv)``, ``Y0 = Q_k Wq Q_n``, and the objective is ``tr(X^T G X)``, the
numerator of the reported Hessian proxy divided by ``rms(su)^2``.

All state is local to one call: the module holds no caches and is safe to run
from concurrent free-threaded workers (``torch.linalg.cholesky_ex`` is
prewarmed through ``quantize._ensure_cuda_linalg_initialized``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


#: Largest finite FP16 value and the exponent of the smallest normal one.
FP16_MAX = 65504.0
FP16_MIN_NORMAL_EXP = -14
#: One refit step moves no scale by more than this factor either way.
TRUST_RATIO = 2.0
#: Ridge on the unit-diagonal (Jacobi-scaled) su system, raised on a failed factorization.
_RIDGE = 1e-9
_RIDGE_GROWTH = 1e3
_RIDGE_TRIES = 5
#: Elements per column chunk of the [k, n] work matrices.
_CHUNK_ELEMENTS = 1 << 24
#: Range searched for the power-of-two balance between su and sv.
_SHIFT_LIMIT = 40


def scale_refit_iterations(quant_args: dict) -> int:
    """``quant_args["refit_scales"]``: alternating refit rounds, 0 (the default) for none."""
    value = quant_args.get("refit_scales", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("refit_scales must be a non-negative integer")
    return value


#: Prefix of the plain FP16 scales in a packed result when ``plain_scales`` is set.
PLAIN_PREFIX = "plain."


def plain_scales_requested(quant_args: dict) -> bool:
    """``quant_args["plain_scales"]``: also return the scales without the refit, so that one encode yields both
    packages (codes are shared; only the scale tensors differ). Needs ``refit_scales``."""
    value = quant_args.get("plain_scales", False)
    if not isinstance(value, bool):
        raise ValueError("plain_scales must be a bool")
    if value and not scale_refit_iterations(quant_args):
        raise ValueError("plain_scales needs refit_scales")
    return value


def plain_tensors(tensors: dict) -> dict:
    """The ``plain_scales`` entries of a packed result, keyed as packed (``plain.suh`` -> ``suh``)."""
    return {key[len(PLAIN_PREFIX):]: value for key, value in tensors.items() if key.startswith(PLAIN_PREFIX)}


@dataclass(frozen=True)
class ScaleRefit:
    """Result of :func:`refit_exl3_scales`.

    ``su`` / ``sv`` are FP32 holding FP16 values (the tensors to serialize),
    shaped like the inputs; when no step was accepted they are the input
    tensors themselves. ``error_before`` / ``error_after`` are
    ``tr(X^T G X)`` at the plain FP16 cast and at the kept scales, infinite
    when that cast overflows; after an accepted step ``error_after`` is finite
    and not negative."""

    su: torch.Tensor
    sv: torch.Tensor
    accepted: int
    exponent_shift: int
    error_before: float
    error_after: float
    status: str


def fp16_exponent_shift(su: torch.Tensor, sv: torch.Tensor) -> int:
    """The power of two ``e`` to serialize ``su * 2^e`` and ``sv * 2^-e``.

    The product ``su_i sv_j`` is unchanged exactly. ``0`` when every non-zero
    magnitude of both vectors is already a normal FP16 value; otherwise the
    smallest ``|e|`` that makes them all normal. When none does, overflow is
    avoided first (it makes the tensor useless) and only then the largest
    log2 excursion into the subnormal range (it only costs precision)."""
    log2_max = math.log2(FP16_MAX)

    def bounds(x: torch.Tensor):
        mag = x.detach().abs().flatten().to(torch.float64)
        mag = mag[mag > 0]
        if mag.numel() == 0:
            return None
        return math.log2(float(mag.min())), math.log2(float(mag.max()))

    u, v = bounds(su), bounds(sv)
    if u is None or v is None:
        return 0
    best_key, best = None, 0
    for e in range(-_SHIFT_LIMIT, _SHIFT_LIMIT + 1):
        overflow = min(log2_max - u[1] - e, log2_max - v[1] + e)
        subnormal = min(u[0] + e, v[0] - e) - FP16_MIN_NORMAL_EXP
        key = (min(overflow, 0.0), min(subnormal, 0.0), -abs(e), e)
        if best_key is None or key > best_key:
            best_key, best = key, e
    return best


def _column_chunks(k: int, n: int):
    step = max(1, _CHUNK_ELEMENTS // max(k, 1))
    for start in range(0, n, step):
        yield slice(start, min(start + step, n))


class _Problem:
    """The refit objective of one matrix in the coordinates of the module docstring."""

    def __init__(self, weight_r, weight_q, su, sv, H, reg_addend, device, had_k, had_n):
        from . import quantize as Q

        k, n = weight_r.shape
        f64 = torch.float64
        self.k, self.n, self.device = k, n, device
        self.su = su.reshape(k).to(device=device, dtype=f64)
        self.sv = sv.reshape(n).to(device=device, dtype=f64)
        G = H.to(device=device, dtype=f64, copy=True)
        Q.blockwise_preapply_had_r_(G, had_k)
        Q.blockwise_preapply_had_l_(G, had_k)
        G.diagonal().sub_(float(reg_addend))
        self.G = (G + G.T).mul_(0.5)
        del G
        E0 = (weight_r.to(device) - weight_q.to(device)).to(f64)
        Q.blockwise_preapply_had_l_(E0, had_k)
        Q.blockwise_preapply_had_r_(E0, had_n)
        E0 *= self.sv
        self.E0 = E0
        Y0 = weight_q.to(device=device, dtype=f64, copy=True)
        Q.blockwise_preapply_had_l_(Y0, had_k)
        Q.blockwise_preapply_had_r_(Y0, had_n)
        self.Y0 = Y0

    def chunks(self):
        return _column_chunks(self.k, self.n)

    def error(self, rho, s, c):
        """FP64 error columns ``c`` of the reconstruction at (rho, s)."""
        return self.E0[:, c] + self.Y0[:, c] * (self.sv[c].unsqueeze(0) - rho.unsqueeze(1) * s[c].unsqueeze(0))

    def objective(self, rho, s) -> torch.Tensor:
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        for c in self.chunks():
            X = self.error(rho, s, c)
            total += (X * (self.G @ X)).sum()
        return total

    def difference(self, a, b) -> torch.Tensor:
        """``objective(a) - objective(b)`` as ``tr((Xa - Xb)^T G (Xa + Xb))``: no cancellation against the
        (much larger) objective itself, so its sign stays reliable for very small steps."""
        (rho_a, s_a), (rho_b, s_b) = a, b
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        for c in self.chunks():
            prod_a = rho_a.unsqueeze(1) * s_a[c].unsqueeze(0)
            prod_b = rho_b.unsqueeze(1) * s_b[c].unsqueeze(0)
            D = self.Y0[:, c] * (prod_b - prod_a)
            S = 2.0 * self.E0[:, c] + self.Y0[:, c] * (2.0 * self.sv[c].unsqueeze(0) - prod_a - prod_b)
            total += (D * (self.G @ S)).sum()
        return total

    def sv_step(self, rho, s) -> torch.Tensor:
        """Exact per-column minimizer of the objective over s, within the trust interval."""
        a = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        g = torch.zeros_like(a)
        for c in self.chunks():
            Z = self.Y0[:, c] * rho.unsqueeze(1)
            GZ = self.G @ Z
            a[c] = (Z * GZ).sum(dim=0)
            g[c] = (GZ * self.error(rho, s, c)).sum(dim=0)
        live = (a > 0) & (s != 0)
        delta = torch.where(live, g / torch.where(live, a, torch.ones_like(a)), torch.zeros_like(a))
        ratio = 1.0 + delta / torch.where(s != 0, s, torch.ones_like(s))
        ratio = ratio.clamp(1.0 / TRUST_RATIO, TRUST_RATIO)
        return torch.where(live, s * ratio, s)

    def su_step(self, rho, s) -> torch.Tensor | None:
        """Schur-product Cholesky direction for rho, then the exact feasible line search along it."""
        from . import quantize as Q

        k = self.k
        QQt = torch.zeros((k, k), dtype=torch.float64, device=self.device)
        g = torch.zeros(k, dtype=torch.float64, device=self.device)
        for c in self.chunks():
            Qc = self.Y0[:, c] * (rho.unsqueeze(1) * s[c].unsqueeze(0))
            QQt += Qc @ Qc.T
            g += (Qc * (self.G @ self.error(rho, s, c))).sum(dim=1)
        A = QQt.mul_(self.G)
        diag = A.diagonal().clone()
        idx = (diag > 0).nonzero().flatten()
        if idx.numel() == 0:
            return None
        scale = diag[idx].rsqrt()
        As = A[idx][:, idx] * scale.unsqueeze(0) * scale.unsqueeze(1)
        gs = (g[idx] * scale).unsqueeze(1)
        if As.is_cuda:
            Q._ensure_cuda_linalg_initialized(As.device)
        eye = torch.eye(As.shape[0], dtype=As.dtype, device=As.device)
        ridge, L = _RIDGE, None
        for _ in range(_RIDGE_TRIES):
            L, info = torch.linalg.cholesky_ex(As + ridge * eye)
            if int(info.item()) == 0:
                break
            ridge, L = ridge * _RIDGE_GROWTH, None
        if L is None:
            return None
        d = torch.zeros(k, dtype=torch.float64, device=self.device)
        d[idx] = torch.cholesky_solve(gs, L).flatten() * scale
        dg = float(d @ g)
        dAd = float(d @ (A @ d))
        if not (dg > 0 and dAd > 0 and math.isfinite(dg) and math.isfinite(dAd)):
            return None
        t = dg / dAd
        up, down = d > 0, d < 0
        if bool(up.any()):
            t = min(t, float(((TRUST_RATIO - 1.0) / d[up]).min()))
        if bool(down.any()):
            t = min(t, float(((1.0 / TRUST_RATIO - 1.0) / d[down]).min()))
        return rho * (1.0 + t * d)

    def serialize(self, rho, s, shift: int):
        """``(suh, svh, rho, s)``: the FP16 tensors of a candidate, ``2^shift`` moved from sv to su, and the
        coordinates they actually represent; ``None`` when the cast overflows."""
        suh = (self.su * rho * 2.0 ** shift).to(torch.float16)
        svh = (s * 2.0 ** -shift).to(torch.float16)
        if not (bool(torch.isfinite(suh).all()) and bool(torch.isfinite(svh).all())):
            return None
        dead = self.su == 0
        rho_a = suh.to(torch.float64) / self.su.masked_fill(dead, 1.0)
        return suh, svh, rho_a.masked_fill(dead, 1.0), svh.to(torch.float64)


@torch.no_grad()
def refit_exl3_scales(
    weight_r: torch.Tensor,
    weight_q: torch.Tensor,
    su: torch.Tensor,
    sv: torch.Tensor,
    H: torch.Tensor,
    *,
    reg_addend: float,
    iterations: int,
    device: torch.device,
    had_k: int,
    had_n: int,
) -> ScaleRefit:
    """Refit ``su`` [k, 1] and ``sv`` [1, n] of one encoded matrix; see the module docstring.

    ``weight_r`` / ``weight_q`` are the regularized matrix and its LDLQ
    reconstruction [k, n] (either device), ``H`` the finished ``H_t`` built
    with ``su / rms(su)`` and ``reg_addend`` its diagonal regularizer."""
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("refit_exl3_scales needs a positive iteration count")
    P = _Problem(weight_r, weight_q, su, sv, H, reg_addend, device, had_k, had_n)

    # The baseline is the plain FP16 cast, exactly what is serialized without a refit.
    start = (torch.ones_like(P.su), P.sv)
    plain = P.serialize(*start, 0)
    best = None if plain is None else plain[2:]
    error_before = error = math.inf if best is None else float(P.objective(*best).item())
    kept, accepted, total_shift = None, 0, 0

    def consider(rho, s) -> bool:
        nonlocal best, error, kept, accepted, total_shift
        shift = fp16_exponent_shift(P.su * rho, s)
        cand = P.serialize(rho, s, shift)
        if cand is None:
            return False
        if best is None:
            value = float(P.objective(*cand[2:]).item())
        else:
            change = float(P.difference(cand[2:], best).item())
            if not change < 0.0:
                return False
            value = error + change
        if not (math.isfinite(value) and value >= 0.0):
            return False
        best, error, kept = cand[2:], value, cand[:2]
        accepted += 1
        total_shift += shift
        return True

    if fp16_exponent_shift(P.su, P.sv):
        consider(*start)                   # the same scales, balanced into the FP16 normal range
    if best is not None:
        for _ in range(iterations):
            progressed = consider(best[0], P.sv_step(*best))
            rho = P.su_step(*best)
            if rho is not None:
                progressed = consider(rho, best[1]) or progressed
            if not progressed:
                break

    if kept is None:
        status = "nonfinite_fp16_cast" if best is None else "no_improvement"
        return ScaleRefit(su, sv, 0, 0, error_before, error, status)
    suh, svh = kept
    return ScaleRefit(
        su=suh.to(torch.float32).reshape(su.shape),
        sv=svh.to(torch.float32).reshape(sv.shape),
        accepted=accepted,
        exponent_shift=total_shift,
        error_before=error_before,
        error_after=error,
        status="ok",
    )
