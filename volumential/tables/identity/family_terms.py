# SPDX-License-Identifier: MIT
"""The description of a homogeneous kernel, as data.

A :class:`Kernel` is a sum of monomials in the offset ``d = u - xi`` times
powers of its length and of that length's logarithm.  The module has the
operations a builder needs of it: derivatives, sums and multiples, the part a
logarithm multiplies, and the few functions it takes on a line.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np


__all__ = [
    "Kernel",
    "combination",
    "family_member",
    "line_combination",
    "line_terms",
    "log_power",
    "power",
]


@dataclass(frozen=True)
class Kernel:
    """A homogeneous kernel ``sum c d^beta r^p (log r)^m`` of the offset ``d``.

    Homogeneous up to its logarithms: a change of length by ``lam`` multiplies
    it by a power of ``lam`` and adds a polynomial times ``log lam``.

    :attr terms: pairs of ``(beta, p, m)`` and the coefficient ``c``, sorted.
    :attr dim: the number of dimensions.
    """

    terms: tuple[tuple[tuple[tuple[int, ...], int, int], float], ...]
    dim: int = 3

    @classmethod
    def _collect(cls, terms: Sequence[tuple[Any, float]], dim: int) -> Kernel:
        total: dict[Any, float] = {}
        for key, c in terms:
            total[key] = total.get(key, 0.0) + c
        kernel = cls(tuple(sorted((k, c) for k, c in total.items() if c != 0.0)),
                     dim)
        if len({sum(beta) + p for (beta, p, _m), _ in kernel.terms}) > 1:
            raise ValueError("the terms of a kernel must have one degree")
        return kernel

    def diff(self, axis: int) -> Kernel:
        """The derivative along *axis* of the target's coordinates."""
        out: list[tuple[Any, float]] = []
        for (beta, p, m), c in self.terms:
            up, down = list(beta), list(beta)
            up[axis] += 1
            down[axis] -= 1
            # d/d xi = -d/d d of d^beta r^p (log r)^m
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
        return self._collect([(key, factor * c) for key, c in self.terms], self.dim)

    __rmul__ = __mul__

    def __truediv__(self, divisor: float) -> Kernel:
        return self._collect([(key, c / divisor) for key, c in self.terms], self.dim)

    def __neg__(self) -> Kernel:
        return self * -1.0

    @property
    def degree(self) -> int:
        """Degree of homogeneity, that of the logarithm being 0."""
        (beta, p, _m), _ = self.terms[0]
        return sum(beta) + p

    @property
    def is_radial(self) -> bool:
        """Whether the kernel depends on the distance only."""
        return all(not any(beta) for (beta, _p, _m), _ in self.terms)

    @property
    def has_parity(self) -> bool:
        """Whether a change of an offset's sign changes at most the kernel's."""
        return len({tuple(b % 2 for b in beta)
                    for (beta, _p, _m), _ in self.terms}) == 1

    @property
    def log_part(self) -> Kernel | None:
        """What ``log r`` multiplies, or ``None`` for a kernel without it.

        It is what ``log lam`` multiplies when lengths grow by ``lam``, and
        ``r dk/dr - degree k``, the source term of the Euler identity.

        :raises NotImplementedError: for a square of a logarithm.
        """
        if any(m > 1 for (_beta, _p, m), _ in self.terms):
            raise NotImplementedError("a power of the logarithm above 1")
        terms = [((beta, p, 0), c) for (beta, p, m), c in self.terms if m]
        return self._collect(terms, self.dim) if terms else None

    def __call__(self, d: Sequence[np.ndarray], r2: np.ndarray) -> np.ndarray:
        """Values at offsets *d* of squared length *r2*."""
        r = np.sqrt(r2)
        log_r = 0.5 * np.log(r2) if self.log_part else None
        out = 0.0
        for (beta, _p, m), c in self.terms:
            term: Any = c
            for axis, b in enumerate(beta):
                for _ in range(b):
                    term = term * (d[axis] / r)
            out = out + (term * log_r if m else term)
        return out * r ** float(self.degree)


def power(p: int, dim: int = 3) -> Kernel:
    """The kernel ``r^p``."""
    return Kernel((((((0,) * dim), p, 0), 1.0),), dim)


def log_power(p: int, dim: int = 2) -> Kernel:
    """The kernel ``r^p log r``."""
    return Kernel((((((0,) * dim), p, 1), 1.0),), dim)


def family_member(kernel_type: str, dim: int = 3) -> Kernel:
    """The member of a table's kernel type, such as ``"Biharmonic-Dxy"``."""
    family, _, axes = kernel_type.partition("-D")
    scaled = {
        (3, "Laplace"): power(-1) / (4.0 * math.pi),
        (3, "Biharmonic"): -power(1) / (8.0 * math.pi),
        (2, "Laplace"): -log_power(0) / (2.0 * math.pi),
        (2, "Biharmonic"): log_power(2) / (8.0 * math.pi),
    }
    kernel = scaled[dim, family]
    for axis in axes:
        kernel = kernel.diff("xyz".index(axis))
    return kernel


@lru_cache(maxsize=4096)
def line_terms(
    kernel: Kernel, line: int
) -> dict[tuple[int, int, int], list[tuple[tuple[int, ...], int, float]]]:
    """The functions of the offset ``l`` along a line that make up the kernel.

    Even powers of ``l`` go into the distance, ``l^2 = r^2 - delta^2`` with
    ``delta`` the target's distance from the line, so that every term becomes
    ``l^eps r^p (log r)^m``, ``eps`` 0 or 1, times a constant of the line.

    :arg line: the line's axis.
    :returns: per ``(eps, p, m)`` its factors, each as the powers of the
        offsets (that of *line* zero), the power of ``delta^2`` and the
        coefficient.
    """
    out: dict[tuple[int, int, int], list[tuple[tuple[int, ...], int, float]]] = {}
    for (beta, p, m), c in kernel.terms:
        half, eps = divmod(beta[line], 2)
        across = tuple(0 if axis == line else b for axis, b in enumerate(beta))
        for i in range(half + 1):
            # (r^2 - delta^2)^half
            out.setdefault((eps, p + 2 * (half - i), m), []).append(
                (across, i, c * math.comb(half, i) * (-1) ** i))
    return {key: terms for key, terms in out.items()
            if any(_merged(terms).values())}


def _merged(terms: Sequence[tuple[tuple[int, ...], int, float]]) -> dict[Any, float]:
    total: dict[Any, float] = {}
    for powers, i, c in terms:
        total[powers, i] = total.get((powers, i), 0.0) + c
    return total


#: The power of ``delta`` that comes with each function of a line in 3D: with
#: it the moments of ``l^eps r^p`` keep one size as ``delta`` goes to zero.
_DELTA_POWER = {
    (0, 1): 0, (0, -1): 0, (1, -1): 0, (1, -3): 0, (0, -3): 2, (1, -5): 2,
    (0, -5): 4}


def line_combination(
    kernel: Kernel, line: int, across: tuple[int, int],
    functions: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """A 3D kernel on a line along the axis *line*, from the *functions* of it.

    A function is ``(eps, p)`` for ``l^eps r^p`` times the power of ``delta``
    that keeps its moments of one size as ``delta`` goes to zero.

    :returns: ``(C, lift)``: the kernel is the sum over the functions ``f`` of
        ``f_i sum_jk C[i, j, k] a^j b^k sum_s lift[i, s] delta^(s - 1)``, with
        ``a, b`` the offsets along the axes *across* over ``delta``.
    :raises NotImplementedError: if it is not a combination of *functions*.
    """
    top = max(1, *(sum(b for axis, b in enumerate(beta) if axis != line)
                   for (beta, _p, _m), _ in kernel.terms))
    out = np.zeros((len(functions), top + 1, top + 1))
    lift = np.zeros((len(functions), 3))
    for (eps, p, m), terms in line_terms(kernel, line).items():
        if m or (eps, p) not in functions:
            raise NotImplementedError(
                f"no line moments for l^{eps} r^{p}" + " log r" * bool(m))
        i = list(functions).index((eps, p))
        # one power of delta per function, as the kernel is homogeneous
        extra = kernel.degree - eps - p - _DELTA_POWER[eps, p]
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
    """Coefficients that make *kernel* a combination of *bases*, by name.

    The terms are matched one by one, so the combination holds as an identity
    between functions.

    :raises ValueError: if there is none, or more than one.
    """
    keys = sorted({key for k in (kernel, *bases.values()) for key, _ in k.terms})
    matrix = np.array([[dict(k.terms).get(key, 0.0) for k in bases.values()]
                       for key in keys])
    rhs = np.array([dict(kernel.terms).get(key, 0.0) for key in keys])
    solution, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    if rank < len(bases):
        raise ValueError("the bases are linearly dependent")
    if not np.allclose(matrix @ solution, rhs, rtol=0.0,
                       atol=1e-13 * np.max(np.abs(rhs))):
        raise ValueError("the kernel is not a combination of the bases")
    return dict(zip(bases, map(float, solution), strict=True))
