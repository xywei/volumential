# SPDX-License-Identifier: MIT
"""Compiled panel-excluding far-field evaluator and combined BIE operator."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm._bie_common.dispatch import as_f64, make_rows as _make_rows
from volumential.fmm._bie_common.solvers import check_dl_constant_identity
from volumential.fmm._surface_bie_kernels import (
    native_c_surface_bie_kernel as _surface_bie_kernel,
)
from volumential.fmm.compressed_bbq import (
    CompressedBBQOperator,
    IntrinsicPatchSurface,
    KernelFamily,
)
from volumential.fmm.fast_surface_bie._backend import (
    _FAMILY_TO_CODE,
    LowRankFormat,
    NearBackendMode,
    _eval_combined_greens_3d,
    _pack_far_csr,
    compiled_backend_available,
)
from volumential.fmm.fast_surface_bie.near_field import (
    CompiledDenseNearField,
    CompiledHybridNearField,
)


class CompiledFarFieldDirect:
    """Compiled Loopty Native-C + OpenMP direct far-field evaluator."""

    def __init__(
        self, surface: IntrinsicPatchSurface,
        far_neighbors: tuple[tuple[int, ...], ...], *,
        kernel_family: KernelFamily, param: float = 0.0,
        beta_dl: complex | float = 1.0, gamma_sl: complex | float = 0.0,
    ) -> None:
        if kernel_family not in _FAMILY_TO_CODE:
            raise ValueError(
                "CompiledFarFieldDirect supports laplace/yukawa/helmholtz, "
                f"got {kernel_family!r}"
            )
        self.surface, self.kernel_family = surface, kernel_family
        self.kernel_code, self.param = _FAMILY_TO_CODE[kernel_family], float(param)
        self.beta_dl, self.gamma_sl = complex(beta_dl), complex(gamma_sl)
        self.is_complex = bool(
            kernel_family == "helmholtz"
            or self.beta_dl.imag != 0.0 or self.gamma_sl.imag != 0.0
        )
        self.far_neighbors = far_neighbors
        self.far_row_ptr, self.far_src = _pack_far_csr(far_neighbors)
        self._far_src_rows = _make_rows(self.far_row_ptr, self.far_src)
        self._x, self._y, self._z = (as_f64(surface.nodes[:, d]) for d in range(3))
        self._nx, self._ny, self._nz = (
            as_f64(surface.normals[:, d]) for d in range(3)
        )
        self._weights = as_f64(surface.quad_weights)
        self._bound_plans: dict[tuple[bool, bool], tuple[Any, ...]] = {}

    @classmethod
    def from_operator(
        cls, op: CompressedBBQOperator, *,
        beta_dl: complex | float | None = None,
        gamma_sl: complex | float | None = None,
    ) -> CompiledFarFieldDirect:
        """Build a :class:`CompiledFarFieldDirect` matching ``op``."""
        if op.config.windowed_dmk:
            raise ValueError("CompiledFarFieldDirect requires windowed_dmk=False")
        if beta_dl is None and gamma_sl is None:
            beta_dl, gamma_sl = (1.0, 0.0) if op.spec.is_double else (0.0, 1.0)
        return cls(
            op.surface, op._far_neighbors, kernel_family=op.spec.family,
            param=op.spec.param, beta_dl=0.0 if beta_dl is None else beta_dl,
            gamma_sl=0.0 if gamma_sl is None else gamma_sl,
        )

    def _get_bound_plan(
        self, *, is_helmholtz: bool, parallel: bool
    ) -> tuple[Any, ...]:
        key = (bool(is_helmholtz), bool(parallel))
        if key in self._bound_plans:
            return self._bound_plans[key]
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        geom: dict[str, Any] = {
            "far_src": self._far_src_rows,
            "px": self._x.reshape(n_p, n_b), "py": self._y.reshape(n_p, n_b),
            "pz": self._z.reshape(n_p, n_b), "nx": self._nx.reshape(n_p, n_b),
            "ny": self._ny.reshape(n_p, n_b), "nz": self._nz.reshape(n_p, n_b),
            "param": float(self.param),
        }
        sw_re, out_re = np.empty((n_p, n_b)), np.empty((n_p, n_b))
        if not is_helmholtz:
            fn = _surface_bie_kernel(
                "far_direct_apply_real", "<f8", parallel=parallel,
                is_yukawa=(self.kernel_family == "yukawa"),
            ).bind(
                **geom, sw=sw_re, beta_dl=float(self.beta_dl.real),
                gamma_sl=float(self.gamma_sl.real), out=out_re,
            )
            plan: tuple[Any, ...] = (sw_re, None, out_re, None, fn)
        else:
            sw_im, out_im = np.empty((n_p, n_b)), np.empty((n_p, n_b))
            fn = _surface_bie_kernel(
                "far_direct_apply_helmholtz", "<f8", parallel=parallel
            ).bind(
                **geom, sw_re=sw_re, sw_im=sw_im,
                beta_re=float(self.beta_dl.real), beta_im=float(self.beta_dl.imag),
                gamma_re=float(self.gamma_sl.real),
                gamma_im=float(self.gamma_sl.imag),
                out_re=out_re, out_im=out_im,
            )
            plan = (sw_re, sw_im, out_re, out_im, fn)
        self._bound_plans[key] = plan
        return plan

    def apply(
        self, density: np.ndarray, *, n_threads: int = 0, use_compiled: bool = True
    ) -> np.ndarray:
        """Evaluate the panel-excluding far-field layer potential on ``density``."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        n_tot, vec = n_p * n_b, np.asarray(density).reshape(n_p * n_b)
        if not self.is_complex and bool(np.iscomplexobj(vec)):
            kw = {"n_threads": n_threads, "use_compiled": use_compiled}
            return (
                self.apply(np.real(vec), **kw) + 1j * self.apply(np.imag(vec), **kw)
            )
        use_c = bool(use_compiled) and compiled_backend_available()
        if use_c and (not self.is_complex or self.kernel_family == "helmholtz"):
            is_h = self.is_complex
            if not (
                (abs(self.beta_dl) > 0.0 or abs(self.gamma_sl) > 0.0)
                and self.far_src.size > 0
            ):
                return np.zeros(n_tot, dtype=np.complex128 if is_h else np.float64)
            sw_re, sw_im, out_re, out_im, fn = self._get_bound_plan(
                is_helmholtz=is_h, parallel=(int(n_threads) != 1 and n_p >= 4)
            )
            if not is_h:
                np.multiply(
                    vec.astype(np.float64, copy=False), self._weights,
                    out=sw_re.ravel(),
                )
                fn()
                return out_re.reshape(n_tot).copy()
            swc = vec.astype(np.complex128, copy=False) * self._weights
            np.copyto(sw_re.ravel(), np.real(swc))
            np.copyto(sw_im.ravel(), np.imag(swc))
            fn()
            return (out_re + 1j * out_im).reshape(n_tot)
        return self._apply_numpy(vec)

    def _apply_numpy(self, vec: np.ndarray) -> np.ndarray:
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_c else np.float64
        sw = (vec.astype(dt, copy=False) * self._weights).reshape(n_p, n_b)
        out = np.zeros((n_p, n_b), dtype=dt)
        for i, f_idx in enumerate(self.far_neighbors):
            if not f_idx:
                continue
            fa = np.asarray(f_idx, dtype=np.int32)
            diff = (
                self.surface.panel_nodes[i][:, None, :]
                - self.surface.panel_nodes[fa].reshape(-1, 3)[None, :, :]
            )
            out[i] = _eval_combined_greens_3d(
                diff, self.surface.panel_normals[fa].reshape(-1, 3)[None, :, :],
                family=self.kernel_family, param=self.param,
                beta_dl=self.beta_dl, gamma_sl=self.gamma_sl, is_complex=is_c,
            ) @ sw[fa].reshape(-1)
        return out.reshape(n_p * n_b)


class CompiledSurfaceBIEOperator:
    """Compiled second-kind surface BIE operator ``alpha*I + beta*D + gamma*S``."""

    def __init__(
        self, *, alpha: complex | float = -0.5,
        op_dl: CompressedBBQOperator | None = None,
        beta: complex | float = 1.0,
        op_sl: CompressedBBQOperator | None = None,
        gamma: complex | float = 0.0,
        near_mode: NearBackendMode = "hybrid",
        low_rank_format: LowRankFormat = "row_id",
        dense_breakeven: float = 0.85,
        n_threads: int = 0, use_compiled: bool = True,
    ) -> None:
        ref = op_dl if op_dl is not None else op_sl
        if ref is None:
            raise ValueError("At least one of op_dl or op_sl must be provided")
        if op_dl is not None and op_sl is not None:
            if op_dl.surface.n_nodes != op_sl.surface.n_nodes:
                raise ValueError("op_dl and op_sl must share the same surface")
            if op_dl._far_neighbors != op_sl._far_neighbors:
                raise ValueError("op_dl and op_sl must share the same far lists")
        self.surface, self.spec = ref.surface, ref.spec
        self.alpha = complex(alpha)
        self.beta = complex(beta) if op_dl is not None else 0.0j
        self.gamma = complex(gamma) if op_sl is not None else 0.0j
        self.n_threads, self.use_compiled = int(n_threads), bool(use_compiled)
        self.is_complex = bool(
            ref.spec.is_complex or self.alpha.imag != 0.0
            or self.beta.imag != 0.0 or self.gamma.imag != 0.0
        )

        def _pack(op: CompressedBBQOperator | None, cf: complex) -> Any:
            if op is None or abs(cf) == 0.0:
                return None
            return (
                CompiledDenseNearField.from_operator(op) if near_mode == "dense"
                else CompiledHybridNearField.from_operator(
                    op, low_rank_format=low_rank_format,
                    dense_breakeven=dense_breakeven,
                )
            )

        self.near_dl, self.near_sl = (
            _pack(op_dl, self.beta), _pack(op_sl, self.gamma)
        )
        self.far = CompiledFarFieldDirect(
            self.surface, ref._far_neighbors, kernel_family=ref.spec.family,
            param=ref.spec.param, beta_dl=self.beta, gamma_sl=self.gamma,
        )
        self.reset_timers()

    def reset_timers(self) -> None:
        """Reset accumulated near/far apply timers and matvec counter."""
        self.total_near_ms = self.total_far_ms = 0.0
        self.n_matvecs = 0

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``alpha * x + beta * D[x] + gamma * S[x]``."""
        vec = np.asarray(x).reshape(self.surface.n_nodes)
        is_c = self.is_complex or bool(np.iscomplexobj(vec))
        av, bv, gv = (
            (c if is_c else float(c.real))
            for c in (self.alpha, self.beta, self.gamma)
        )
        out, t0 = av * vec, time.perf_counter()
        for nf, cf in ((self.near_dl, bv), (self.near_sl, gv)):
            if nf is not None:
                out = out + cf * nf.apply(
                    vec, n_threads=self.n_threads, use_compiled=self.use_compiled
                )
        self.total_near_ms += (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        out = out + self.far.apply(
            vec, n_threads=self.n_threads, use_compiled=self.use_compiled
        )
        self.total_far_ms += (time.perf_counter() - t1) * 1e3
        self.n_matvecs += 1
        return out

    def check_constant_dl_identity(
        self, *, expected: float = -0.5, tol: float | None = None
    ) -> dict[str, float | bool]:
        """Diagnostic check of ``D[1] == expected`` to catch under-resolved rows."""
        if self.spec.family != "laplace" or abs(self.beta) == 0.0:
            raise ValueError("Constant-1 DL identity requires Laplace beta != 0")
        if abs(self.gamma) != 0.0:
            raise ValueError("Constant-1 DL identity requires gamma == 0")
        a0, b0 = float(self.alpha.real), float(self.beta.real)
        return check_dl_constant_identity(
            lambda v: (self.matvec(v) - a0 * v) / b0,
            self.surface.n_nodes, expected=expected, tol=tol,
        )
