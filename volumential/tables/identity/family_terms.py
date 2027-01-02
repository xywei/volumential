# SPDX-License-Identifier: MIT
"""Algebraic description of a homogeneous kernel as data."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np


__all__ = [
    "Kernel", "combination", "family_member", "line_combination",
    "line_terms", "log_power", "power",
]

_DELTA_POWER = {
    (0, 1): 0, (0, -1): 0, (1, -1): 0, (1, -3): 0,
    (0, -3): 2, (1, -5): 2, (0, -5): 4,
}


@dataclass(frozen=True)
class Kernel:
    """Homogeneous kernel ``sum c d^beta r^p (log r)^m`` of offset ``d = u - xi``."""

    terms: tuple[tuple[tuple[tuple[int, ...], int, int], float], ...]
    dim: int = 3

    @classmethod
    def _collect(cls, terms: Sequence[tuple[Any, float]], dim: int) -> Kernel:
        total: dict[Any, float] = {}
        for key, c in terms:
            total[key] = total.get(key, 0.0) + c
        kernel = cls(
            tuple(sorted((k, c) for k, c in total.items() if c != 0.0)), dim)
        if len({sum(beta) + p for (beta, p, _m), _ in kernel.terms}) > 1:
            raise ValueError("the terms of a kernel must have one degree")
        return kernel

    def diff(self, axis: int) -> Kernel:
        """Target-coordinate derivative ``d/d xi_axis``."""
        out: list[tuple[Any, float]] = []
        for (beta, p, m), c in self.terms:
            up, down = list(beta), list(beta)
            up[axis], down[axis] = up[axis] + 1, down[axis] - 1
            out.append(((tuple(up), p - 2, m), -c * p))
            if m:
                out.append(((tuple(up), p - 2, m - 1), -c * m))
            if beta[axis]:
                out.append(((tuple(down), p, m), -c * beta[axis]))
        return self._collect(out, self.dim)

    def __add__(self, other: Kernel) -> Kernel:
        if other.dim != self.dim:
            raise ValueError("the kernels have different dimensions")
        return self._collect([*self.terms, *other.terms], self.dim)

    def __mul__(self, factor: float) -> Kernel:
        return self._collect([(k, factor * c) for k, c in self.terms], self.dim)

    __rmul__ = __mul__

    def __truediv__(self, divisor: float) -> Kernel:
        return self._collect([(k, c / divisor) for k, c in self.terms], self.dim)

    def __neg__(self) -> Kernel:
        return self * -1.0

    @property
    def degree(self) -> int:
        """Degree of homogeneity (that of ``log r`` being 0)."""
        return sum(self.terms[0][0][0]) + self.terms[0][0][1]

    @property
    def is_radial(self) -> bool:
        """Whether the kernel depends on ``r`` alone."""
        return all(not any(beta) for (beta, _p, _m), _ in self.terms)

    @property
    def has_parity(self) -> bool:
        """Whether coordinate sign flips change at most the kernel's sign."""
        return len({tuple(b % 2 for b in beta)
                    for (beta, _p, _m), _ in self.terms}) == 1

    @property
    def log_part(self) -> Kernel | None:
        """Polynomial multiplying ``log r``, or ``None`` if logarithm-free."""
        if any(m > 1 for (_beta, _p, m), _ in self.terms):
            raise NotImplementedError("a power of the logarithm above 1")
        terms = [((beta, p, 0), c) for (beta, p, m), c in self.terms if m]
        return self._collect(terms, self.dim) if terms else None

    def __call__(self, d: Sequence[np.ndarray], r2: np.ndarray) -> np.ndarray:
        """Evaluate at offsets *d* of squared length *r2*."""
        r = np.sqrt(r2)
        log_r = 0.5 * np.log(r2) if self.log_part else None
        out: Any = 0.0
        for (beta, _p, m), c in self.terms:
            term: Any = c
            for axis, b in enumerate(beta):
                for _ in range(b):
                    term = term * (d[axis] / r)
            out = out + (term * log_r if m else term)
        return out * r ** float(self.degree)


def power(p: int, dim: int = 3) -> Kernel:
    """Return the kernel ``r^p`` in *dim* dimensions."""
    return Kernel((((((0,) * dim), p, 0), 1.0),), dim)


def log_power(p: int, dim: int = 2) -> Kernel:
    """Return the kernel ``r^p log r`` in *dim* dimensions."""
    return Kernel((((((0,) * dim), p, 1), 1.0),), dim)


def family_member(kernel_type: str, dim: int = 3) -> Kernel:
    """Return the :class:`Kernel` for a named *kernel_type*."""
    family, _, axes = kernel_type.partition("-D")
    kernel = {
        (3, "Laplace"): power(-1) / (4.0 * math.pi),
        (3, "Biharmonic"): -power(1) / (8.0 * math.pi),
        (2, "Laplace"): -log_power(0) / (2.0 * math.pi),
        (2, "Biharmonic"): log_power(2) / (8.0 * math.pi),
    }[dim, family]
    for axis in axes:
        kernel = kernel.diff("xyz".index(axis))
    return kernel


@lru_cache(maxsize=4096)
def line_terms(
    kernel: Kernel, line: int
) -> dict[tuple[int, int, int], list[tuple[tuple[int, ...], int, float]]]:
    """Decompose *kernel* along *line* into ``l^eps r^p (log r)^m`` terms."""
    out: dict[tuple[int, int, int], list[tuple[tuple[int, ...], int, float]]] = {}
    for (beta, p, m), c in kernel.terms:
        half, eps = divmod(beta[line], 2)
        across = tuple(0 if axis == line else b for axis, b in enumerate(beta))
        for i in range(half + 1):
            out.setdefault((eps, p + 2 * (half - i), m), []).append(
                (across, i, c * math.comb(half, i) * (-1) ** i))
    result = {}
    for key, terms in out.items():
        merged: dict[Any, float] = {}
        for powers, i, c in terms:
            merged[powers, i] = merged.get((powers, i), 0.0) + c
        if any(merged.values()):
            result[key] = terms
    return result


def line_combination(
    kernel: Kernel, line: int, across: tuple[int, int],
    functions: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Express a 3D *kernel* along *line* as a combination of *functions*."""
    top = max(1, *(sum(b for axis, b in enumerate(beta) if axis != line)
                   for (beta, _p, _m), _ in kernel.terms))
    out, lift = np.zeros((len(functions), top + 1, top + 1)), np.zeros(
        (len(functions), 3))
    fn_list = list(functions)
    for (eps, p, m), terms in line_terms(kernel, line).items():
        if m or (eps, p) not in fn_list:
            raise NotImplementedError(
                f"no line moments for l^{eps} r^{p}" + " log r" * bool(m))
        i, extra = fn_list.index((eps, p)), (
            kernel.degree - eps - p - _DELTA_POWER[eps, p])
        if extra not in (-1, 0, 1):
            raise NotImplementedError(
                f"no line moments for l^{eps} r^{p} times delta^{extra}")
        lift[i, extra + 1] = 1.0
        for powers, _half, c in terms:
            out[i, powers[across[0]], powers[across[1]]] += c
    return out, lift


def combination(
    kernel: Kernel, bases: Mapping[str, Kernel]
) -> dict[str, float]:
    """Solve for unique coefficients expressing *kernel* in *bases*."""
    keys = sorted({k for item in (kernel, *bases.values()) for k, _ in item.terms})
    mat = np.array([[dict(b.terms).get(k, 0.0) for b in bases.values()]
                    for k in keys])
    rhs = np.array([dict(kernel.terms).get(k, 0.0) for k in keys])
    sol, _, rank, _ = np.linalg.lstsq(mat, rhs, rcond=None)
    if rank < len(bases):
        raise ValueError("the bases are linearly dependent")
    if not np.allclose(mat @ sol, rhs, rtol=0.0, atol=1e-13 * np.max(np.abs(rhs))):
        raise ValueError("the kernel is not a combination of the bases")
    return dict(zip(bases, map(float, sol), strict=True))
