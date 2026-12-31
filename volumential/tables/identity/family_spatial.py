# SPDX-License-Identifier: MIT
"""3D face moments and row evaluation for the kernel-family table builder."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.tables.identity import routes
from volumential.tables.identity.family_compiled import (
    compiled,
    line_arguments,
    weighted_legendre,
)
from volumential.tables.identity.family_terms import (
    Kernel,
    line_combination,
    line_terms,
)
from volumential.tables.identity.region import AxisAlignedBox


__all__ = [
    "center_potential", "euler_rows", "evaluate_rows",
    "gauss_faces", "near_faces",
]

_FACES_PER_CALL = 64
_FACE_KERNELS = {
    "radial_offset_faces": ((0, -1), (0, 1), (1, -1)),
    "directional_stress_faces": ((0, -1), (1, -3), (0, -3), (1, -5), (0, -5)),
}
_EDGE_FUNCTIONS = ((0, 1), (0, -1), (1, -1), (1, -3), (0, -3))


@lru_cache(maxsize=1024)
def _face_kernel(
    kernel: Kernel, normal: int, gauss_axis: int
) -> tuple[str, dict[str, Any]]:
    in_face = [axis for axis in range(3) if axis != normal]
    line = in_face[1 - gauss_axis]
    needed = {(eps, p) for eps, p, _m in line_terms(kernel, line)}
    for name, fns in _FACE_KERNELS.items():
        if needed <= set(fns) and ((0, 1) not in needed or kernel.is_radial):
            comb, lift = line_combination(
                kernel, line, (in_face[gauss_axis], normal), fns)
            return name, {"combine": comb, "lift": lift, "K": comb.shape[1] - 1}
    raise NotImplementedError(
        "no face kernel for the line functions l^eps r^p, (eps, p) in "
        f"{sorted(needed)}")


def gauss_faces(
    kernel: Kernel, normal: int, gauss_axis: int, height: np.ndarray,
    eta0: np.ndarray, eta1: np.ndarray, n: int, n_nodes: int,
) -> np.ndarray:
    """Face moments ``(N, n, n)``: Gauss in *gauss_axis*, closed form across."""
    e_gauss, e_line = (eta0, eta1) if gauss_axis == 0 else (eta1, eta0)
    nodes, wp = weighted_legendre(n, n_nodes)
    name, own = _face_kernel(kernel, normal, gauss_axis)
    args = {"nodes": nodes, "wp": wp, **line_arguments(n, _FACES_PER_CALL), **own}
    out = np.empty((height.size, n, n))
    for start in range(0, height.size, _FACES_PER_CALL):
        part = slice(start, start + _FACES_PER_CALL)
        faces = np.zeros((n, n, height[part].size))
        compiled(name)(
            **args, height=height[part], e_gauss=e_gauss[part],
            e_line=e_line[part], faces=faces)
        out[part] = faces.transpose(2, 0, 1) if gauss_axis == 0 else faces.T
    return out


class _NearFaces:
    def __init__(self, height: np.ndarray, eta: np.ndarray, n: int) -> None:
        self.height, self.eta, self.n = height, eta, n
        self.made: dict[tuple[int, int, int, int], np.ndarray] = {}
        self.radial: dict[tuple[int, int], np.ndarray] = {}
        self.inside = np.stack([1 - eta[0], 1 + eta[0], 1 - eta[1], 1 + eta[1]])
        self.offset = np.stack([1 - eta[0], -1 - eta[0], 1 - eta[1], -1 - eta[1]])
        self.delta2 = height * height + self.offset**2
        self._edges_by_n: dict[int, np.ndarray] = {}

    def _edge_bundle(self, n: int) -> np.ndarray:
        if n not in self._edges_by_n:
            out = np.empty((5, 4, n, self.height.size))
            compiled("edge_functions")(
                **line_arguments(n, self.height.size), dist2=self.delta2,
                along=self.eta[[1, 1, 0, 0]], out=out)
            self._edges_by_n[n] = out
        return self._edges_by_n[n]

    def edge(self, side: int, powers: tuple[int, int, int], p: int) -> np.ndarray:
        fixed = side // 2
        comb, lift = line_combination(
            Kernel((((powers, p, 0), 1.0),)), 1 - fixed, (fixed, 2), _EDGE_FUNCTIONS)
        delta, on_edges = np.sqrt(self.delta2[side]), self._edge_bundle(self.n)
        c0, c1, out = (self.offset[side] / delta, self.height / delta,
                       np.zeros((self.n, self.height.size)))
        for f, a, b in np.argwhere(comb):
            out += (comb[f, a, b] * c0**a * c1**b
                    * delta ** (np.argmax(lift[f]) - 1.0)) * on_edges[f, side]
        return out

    def _radial(self, p: int, n: int) -> np.ndarray:
        if (p, n) not in self.radial:
            bundle = self._edge_bundle(n)
            self.radial[-1, n] = np.empty((n, n, self.height.size))
            self.radial[1, n] = np.empty((n, n, self.height.size))
            compiled("recurrence_faces")(
                n=n - 1, height=self.height, eta=self.eta,
                edge=np.ascontiguousarray(bundle[0]),
                edge0=np.ascontiguousarray(bundle[1, :, 0, :]),
                inverse=self.radial[-1, n], distance=self.radial[1, n])
        return self.radial[p, n]

    def moments(self, powers: tuple[int, int, int], p: int) -> np.ndarray:
        key = (*powers, p)
        if key not in self.made:
            self.made[key] = self._make(powers, p)
        return self.made[key]

    def _make(self, powers: tuple[int, int, int], p: int) -> np.ndarray:
        i, j, k = powers
        n, out = self.n, np.empty((self.n, self.n, self.height.size))
        if k and p >= -1:
            return self.height**k * self.moments((i, j, 0), p)
        if i == j == 0 and p in (-1, 1):
            return self._radial(p, n)
        if i + j == 1 and p == -1:
            ab = self._radial(-1, n + 1)
            m = ab.swapaxes(0, 1) if j else ab
            compiled("times_offset")(
                eta=self.eta[j], moments=np.ascontiguousarray(m[:, :n]), out=out)
            return out.swapaxes(0, 1) if j else out
        if i + j and p <= -3:
            axis = 0 if i else 1
            lo = (i - (axis == 0), j - (axis == 1), k)
            m = self.moments(lo, p + 2)
            compiled("by_parts")(
                moments=np.ascontiguousarray(m.swapaxes(0, 1) if axis else m),
                plus=self.edge(2 * axis, lo, p + 2),
                minus=self.edge(2 * axis + 1, lo, p + 2), out=out)
            out = out.swapaxes(0, 1) if axis else out
            if lo[axis]:
                out = out - lo[axis] * self.moments(
                    (i - 2 * (axis == 0), j - 2 * (axis == 1), k), p + 2)
            return out / (p + 2)
        if p == -3 and k:
            compiled("solid_angle_faces")(
                n=n - 1, height=self.height, eta=self.eta,
                first=np.ascontiguousarray(self.moments((1, 0, 1), -3)),
                second=np.ascontiguousarray(self.moments((0, 1, 1), -3)), out=out)
            return self.height ** (k - 1) * out
        if p < -3 and k > 2:
            edge = np.stack([self.inside[s] * self.edge(s, (0, 0, k - 2), p + 2)
                             for s in range(4)])
            compiled("lowered_faces")(
                eta=self.eta, edge=edge, out=out, p=float(p + 2),
                moments=np.ascontiguousarray(self.moments((0, 0, k - 2), p + 2)))
            return out
        raise NotImplementedError(f"no recurrence for d^{powers} r^{p} on a face")


def near_faces(
    kernel: Kernel, normal: int, height: np.ndarray, eta0: np.ndarray,
    eta1: np.ndarray, n: int,
) -> np.ndarray:
    """Face moments ``(N, n, n)`` by in-face recurrences."""
    local = [*(axis for axis in range(3) if axis != normal), normal]
    out = np.empty((height.size, n, n))
    for start in range(0, height.size, _FACES_PER_CALL):
        part = slice(start, start + _FACES_PER_CALL)
        faces = _NearFaces(height[part], np.stack([eta0[part], eta1[part]]), n)
        total = np.zeros((n, n, faces.height.size))
        for (beta, p, _m), c in kernel.terms:
            total += c * faces.moments(
                (beta[local[0]], beta[local[1]], beta[local[2]]), p)
        out[part] = total.transpose(2, 0, 1)
    return out


@lru_cache(maxsize=256)
def center_potential(kernel: Kernel) -> float:
    """Integral over ``[-1, 1]^3`` at its centre from its six faces."""
    sides, center = np.array([1.0, -1.0]), np.zeros(2)
    return float(np.sum([
        gauss_faces(kernel, normal, 0, sides, center, center, 1, 64)
        for normal in range(3)])) / (3 + kernel.degree)


def euler_rows(
    kernel: Kernel, xi: np.ndarray, faces: np.ndarray,
    basis: np.ndarray | None = None,
) -> np.ndarray:
    """Rows ``(T, n, n, n)`` from face moments ``(3, 2, n, n, T)``."""
    n = faces.shape[2]
    rows, per = np.empty((xi.shape[0], n, n, n)), max(4, 32768 // n**3)
    for start in range(0, xi.shape[0], per):
        p = slice(start, start + per)
        compiled("euler_volume_rows")(
            xi=np.ascontiguousarray(xi[p].T), base=float(3 + kernel.degree),
            faces=np.ascontiguousarray(faces[..., p]), rows=rows[p])
    return rows if basis is None else routes._to_cardinal(rows, (1, 2, 3), basis)


@dataclass(frozen=True)
class _CompiledFaceChannel:
    kernel: Kernel
    normal: int

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        return np.moveaxis(near_faces(
            self.kernel, self.normal, height, eta0, eta1, n), 0, 2)

    def face_moments_semianalytic(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int,
        gauss_axis: int, n_nodes: int,
    ) -> np.ndarray:
        return np.moveaxis(gauss_faces(
            self.kernel, self.normal, gauss_axis, height, eta0, eta1, n, n_nodes),
            0, 2)


def evaluate_rows(
    channel: Any, xi: np.ndarray, setup: routes.RouteSetup,
    plan: routes.RoutePlan, on_rows: Callable[[np.ndarray, np.ndarray], None],
) -> dict[str, float | int]:
    """Evaluate 3D family rows of *xi* via the unified route evaluator."""
    return routes.evaluate_rows(
        xi, setup, plan, channel, AxisAlignedBox(2.0, dim=3), on_rows)
