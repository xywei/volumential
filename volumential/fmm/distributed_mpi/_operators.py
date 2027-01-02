# SPDX-License-Identifier: MIT
"""Per-level 3D FMM translation operators for distributed MPI execution."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.distributed_mpi._collars import ConeCSR
from volumential.fmm.distributed_mpi._comm import (
    DistributedEngineKind,
    DistributedKernelType,
)
from volumential.fmm.ooc_far_field._operators import (
    _apply_wh_m2m_l2l,
    _gl_tensor_grid,
    _HierarchicalLevelOperators,
    _scatter_sparse,
    _walsh_hadamard_signs,
)


def _apply_svd_cone_m2l(
    mp_src: np.ndarray, cone_csrs: tuple[ConeCSR, ...],
    loc_tgt: np.ndarray, b: dict[str, Any],
) -> None:
    n_tgt = int(loc_tgt.shape[0])
    if n_tgt == 0 or mp_src.shape[0] == 0:
        return
    w_sw, w_inv, ext_s, dt = b["w_swaps"], b["w_inv_swaps"], b["ext_scale"], b["dtype"]  # noqa: E501
    for ax in range(3):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = cone_csrs[cp].n_pairs > 0, cone_csrs[cn].n_pairs > 0
        if not hp and not hn:
            continue
        mp_f, loc_ax = (
            mp_src if w_sw[ax] is None else (mp_src @ w_sw[ax].T),
            np.zeros_like(loc_tgt),
        )
        for cid_c, vu, uu, act in (
            (cp, b["v_pos"][ax], b["u_pos"][ax], hp),
            (cn, b["v_neg"][ax], b["u_neg"][ax], hn),
        ):
            if not act:
                continue
            csr, s_red = cone_csrs[cid_c], mp_f @ vu
            t_red, c_t = np.zeros((n_tgt, int(s_red.shape[1])), dt), b["c_signed_t"][cid_c]  # noqa: E501
            t_ids = np.repeat(np.arange(n_tgt, dtype=np.int32), np.diff(csr.starts))
            oc = np.argsort(csr.cid, kind="stable")
            cs_s, ts_s, ss_s = csr.cid[oc], t_ids[oc], csr.sbox[oc]
            uniq, g0s = np.unique(cs_s, return_index=True)
            for cv, g0, g1 in zip(
                uniq.tolist(), g0s.tolist(), np.append(g0s[1:], cs_s.size).tolist(),
                strict=True,
            ):
                np.add.at(t_red, ts_s[g0:g1], s_red[ss_s[g0:g1]] @ c_t[cv])
            loc_ax += ext_s * (t_red @ uu)
        loc_tgt += loc_ax if w_inv[ax] is None else (loc_ax @ w_inv[ax].T)

def _prepare_volumential_svd_bundle(
    ops: Any, ext_scale: float, dtype: np.dtype[Any]
) -> dict[str, Any]:
    from volumential.fmm.taylor_m2l.operators import canonical_list2_cone_tables

    nm, f64 = int(ops.basis.n_modes), np.dtype(np.float64)
    w_y = _scatter_sparse((nm, nm), ops.swap_z2y_val, ops.swap_z2y_col, f64)
    w_x = _scatter_sparse((nm, nm), ops.swap_z2x_val, ops.swap_z2x_col, f64)
    cone_offs = canonical_list2_cone_tables(dim=3)[0]
    vp, vn, up, un, cs_l = [], [], [], [], []
    for ax in range(3):
        cp = ops.cone_pair_ops[ax]
        vc, ut = cp.v_mat.conj(), cp.u_mat.T
        vp.append(np.ascontiguousarray(vc, dtype))
        vn.append(np.ascontiguousarray(vc * cp.v_sgn_z[None, :], dtype))
        up.append(np.ascontiguousarray(ut, dtype))
        un.append(np.ascontiguousarray(ut * cp.u_sgn_z[:, None], dtype))
        for cid in (2 * ax, 2 * ax + 1):
            du, dv, dd = cone_offs[cid].T
            qids = (dd - 2) * 16 + np.abs(du) * 4 + np.abs(dv)
            fx, fy = (du < 0)[:, None], (dv < 0)[:, None]
            su = (np.where(fx, cp.u_sgn_x[None, :], 1.0)
                  * np.where(fy, cp.u_sgn_y[None, :], 1.0))
            sv = (np.where(fx, cp.v_sgn_x[None, :], 1.0)
                  * np.where(fy, cp.v_sgn_y[None, :], 1.0))
            cs_l.append(np.ascontiguousarray(
                (su[:, :, None] * cp.c_quad[qids] * sv[:, None, :]).transpose(0, 2, 1),  # noqa: E501
                dtype,
            ))
    return {
        "w_swaps": (None, w_y, w_x), "w_inv_swaps": (None, w_y.T, w_x.T),
        "v_pos": tuple(vp), "v_neg": tuple(vn), "u_pos": tuple(up),
        "u_neg": tuple(un), "c_signed_t": tuple(cs_l),
        "ext_scale": float(ext_scale), "dtype": dtype,
    }

def _load_svd_engine_fns(engine_kind: str) -> tuple[Any, Any, Any, Any]:
    if engine_kind in ("multipole_cpu", "legendre"):
        from volumential.fmm.taylor_m2l import legendre_basis as lb

        return (lb.build_legendre_basis, lb.eval_legendre_basis,
                lb.build_legendre_octant_m2m, lb.build_legendre_svd_operators)
    if engine_kind == "taylor_svd":
        from volumential.fmm.taylor_m2l import basis as tb, operators as to

        return (tb.build_taylor_basis, tb.eval_taylor_basis,
                tb.build_taylor_octant_m2m, to.build_svd_operators)
    from volumential.fmm.taylor_m2l import rsr_m2m as rm

    return (
        rm.build_so3_basis, rm.eval_so3_basis,
        lambda p, k, pb: rm.build_rsr_dense_octant_m2m(
            rm.build_rsr_m2m_operators(p, p, kind=k, param_child=pb)
        ), rm.build_so3_svd_operators,
    )


class _DistributedLevelOperators:
    """Per-level P2M, M2M, M2L, L2L, L2P operator cache for distributed 3D FMM."""

    def __init__(
        self, *, engine_kind: DistributedEngineKind,
        kernel_type: DistributedKernelType, param: float, order: int, tol: float,
        root_extent: float, quad_order: int, use_native_c: bool = False,
    ) -> None:
        kt, eng = str(kernel_type).lower(), str(engine_kind).lower()
        res = "multipole_cpu" if eng == "auto" else eng
        if kt not in ("laplace", "yukawa", "helmholtz"):
            raise ValueError(f"unsupported kernel_type={kernel_type!r}")
        if kt in ("yukawa", "helmholtz") and float(param) <= 0.0:
            raise ValueError(f"{kt} requires positive param, got {param!r}")
        if res not in (
            "multipole_cpu", "exp_m2l", "taylor_m2l", "taylor_svd", "legendre", "so3"
        ):
            raise ValueError(f"unsupported engine_kind={engine_kind!r}")
        if res in ("exp_m2l", "taylor_m2l") and kt == "helmholtz":
            raise ValueError(f"{res!r} supports real Laplace/Yukawa only")
        self.kernel_type, self.param, self.engine_kind = kt, float(param), res
        self.order, self.tol = int(order), float(tol)
        self.root_extent, self.quad_order = float(root_extent), int(quad_order)
        self.use_native_c, self.is_complex = bool(use_native_c), kt == "helmholtz"
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.real_dtype, self.n_modes = np.dtype(np.float64), (self.order + 1) ** 2
        self.wh_signs = _walsh_hadamard_signs(3, self.real_dtype)
        self._ooc_ops = (
            _HierarchicalLevelOperators(
                engine_kind=res, dim=3, kernel_type=kt,  # type: ignore[arg-type]
                kappa=self.param if kt == "yukawa" else 0.0, order=self.order,
                tol=self.tol, root_extent=self.root_extent,
                quad_order=self.quad_order, dtype=self.real_dtype,
                use_native_c=self.use_native_c,
            ) if res in ("exp_m2l", "taylor_m2l") else None
        )
        self._p2m_l2p_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._m2m_cache: dict[int, Any] = {}
        self._svd_cache: dict[int, dict[str, Any]] = {}
        self._parsed_taylor: Any | None = None

    def _get_parsed_taylor(self) -> Any:
        if self._parsed_taylor is None:
            from volumential.fmm.taylor_m2l.basis import ParsedTaylorKernel

            kt = self.kernel_type
            sgn = 1 if kt == "yukawa" else (-1 if kt == "helmholtz" else 0)
            self._parsed_taylor = ParsedTaylorKernel(
                None, kt, 2, kt == "helmholtz", kt == "laplace",
                -1 if kt == "laplace" else 0, True,
                0.0 if kt == "laplace" else self.param, 1.0, 0.25, (), (), 3, sgn,
            )
        return self._parsed_taylor

    def _build_basis(self, b_l: float) -> Any:
        fn = _load_svd_engine_fns(self.engine_kind)[0]
        if self.engine_kind == "so3":
            return fn(self.order, kind=self.kernel_type, param_b=self.param * b_l)
        pk = self._get_parsed_taylor()
        return fn(self.order, pde_order=pk.pde_order,
                  sigma_b=pk.sigma_at_extent(b_l), dim=3)

    def get_p2m_l2p(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(p2m (q^3, n_modes), l2p (n_modes, q^3))`` matrices."""
        if self._ooc_ops is not None:
            return self._ooc_ops.get_p2m_l2p(level)
        if level not in self._p2m_l2p_cache:
            g = _gl_tensor_grid(self.quad_order, 3)
            bas = self._build_basis(self.root_extent * (0.5 ** int(level)))
            bm = _load_svd_engine_fns(self.engine_kind)[1](bas, g[0], g[1], g[2])
            self._p2m_l2p_cache[level] = (
                np.ascontiguousarray(bm, self.real_dtype),
                np.ascontiguousarray(bm.T, self.real_dtype),
            )
        return self._p2m_l2p_cache[level]

    def _get_m2m_data(
        self, child_level: int
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        if self._ooc_ops is not None:
            return self._ooc_ops._get_m2m_data(child_level)
        if child_level not in self._m2m_cache:
            b_c = self.root_extent * (0.5 ** int(child_level))
            pars = np.asarray(self._build_basis(b_c).parities, np.int32)
            fn = _load_svd_engine_fns(self.engine_kind)[2]
            if self.engine_kind == "so3":
                t_m2m = fn(self.order, self.kernel_type, self.param * b_c)
            else:
                pk = self._get_parsed_taylor()
                t_m2m = fn(self.order, pde_order=pk.pde_order,
                           sigma_child=pk.sigma_at_extent(b_c), dim=3)
            self._m2m_cache[child_level] = (
                np.ascontiguousarray(t_m2m, self.real_dtype), pars,
                [np.flatnonzero(pars == g).astype(np.int32) for g in range(8)],
            )
        return self._m2m_cache[child_level]

    def apply_p2m(self, leaf_weights: np.ndarray, level: int) -> np.ndarray:
        """Apply P2M on ``(n_boxes, q^3) -> (n_boxes, n_modes)``."""
        return np.ascontiguousarray(leaf_weights @ self.get_p2m_l2p(level)[0], self.dtype)  # noqa: E501

    def apply_l2p(self, leaf_locals: np.ndarray, level: int) -> np.ndarray:
        """Apply L2P on ``(n_boxes, n_modes) -> (n_boxes, q^3)``."""
        return np.ascontiguousarray(leaf_locals @ self.get_p2m_l2p(level)[1], self.dtype)  # noqa: E501

    def apply_complete_morton(
        self, data: np.ndarray, child_level: int, *, upward: bool
    ) -> np.ndarray:
        """Apply 8x Walsh-Hadamard M2M (``upward=True``) or L2L on Morton blocks."""
        t_m2m, _, groups = self._get_m2m_data(child_level)
        return _apply_wh_m2m_l2l(
            data, t_m2m, groups, self.wh_signs, upward=upward, dtype=self.dtype
        )

    def apply_octant_batch(
        self, data: np.ndarray, octs: np.ndarray, c_lev: int, *, upward: bool
    ) -> np.ndarray:
        """Apply single-child M2M (``upward=True``) or L2L for arbitrary octants."""
        t_m2m, pars, _ = self._get_m2m_data(c_lev)
        op, out = (t_m2m.T if upward else t_m2m), np.empty_like(data, self.dtype)
        for m_oct in range(8):
            if (idx := np.flatnonzero(octs == m_oct)).size:
                sgn = self.wh_signs[7 ^ m_oct, pars]
                out[idx] = ((data[idx] * sgn[None, :]) @ op) * sgn[None, :]
        return out

    def _get_svd_bundle(self, level: int) -> dict[str, Any]:
        if level not in self._svd_cache:
            b_l, pk = self.root_extent * (0.5 ** int(level)), self._get_parsed_taylor()  # noqa: E501
            eff_b = 1.0 if pk.is_homogeneous else b_l
            ext_s = pk.extent_scale(b_l) if pk.is_homogeneous else 1.0
            fn = _load_svd_engine_fns(self.engine_kind)[3]
            self._svd_cache[level] = _prepare_volumential_svd_bundle(
                fn(self.order, pk, tol=self.tol, box_extent=eff_b), ext_s, self.dtype
            )
        return self._svd_cache[level]

    def apply_m2l_cones(
        self, mp_src: np.ndarray, cone_csrs: tuple[ConeCSR, ...],
        loc_tgt: np.ndarray, level: int,
    ) -> None:
        """Apply 6-cone M2L from *mp_src* into *loc_tgt* at *level*."""
        if all(c.n_pairs == 0 for c in cone_csrs) or loc_tgt.shape[0] == 0:
            return
        if self._ooc_ops is not None:
            self._ooc_ops.apply_m2l_brick(mp_src, cone_csrs, loc_tgt, level)
            return
        _apply_svd_cone_m2l(mp_src, cone_csrs, loc_tgt, self._get_svd_bundle(level))
