# SPDX-License-Identifier: MIT
"""Per-level 3D FMM translation operators for distributed MPI execution."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.distributed_mpi._collars import ConeCSR
from volumential.fmm.distributed_mpi._comm import (
    DistributedEngineKind,
    DistributedKernelType,
)
from volumential.fmm.distributed_mpi._octree import _canonical_list2_cone_tables_3d


def _walsh_hadamard_8(dtype: np.dtype[Any]) -> np.ndarray:
    """Return ``(8, 8)`` 3D Walsh-Hadamard sign matrix ``(-1)^popcount(k&c)``."""
    return np.array([[-1.0 if ((k & c).bit_count() & 1) else 1.0 for c in range(8)]
                     for k in range(8)], dtype=dtype)

def _apply_svd_cone_m2l(
    mp_src: np.ndarray, cone_csrs: tuple[ConeCSR, ...],
    loc_tgt: np.ndarray, b: dict[str, Any],
) -> None:
    """Apply vectorized 6-cone parity-blocked SVD M2L from *mp_src* to *loc_tgt*."""
    n_tgt = int(loc_tgt.shape[0])
    if n_tgt == 0 or mp_src.shape[0] == 0:
        return
    w_sw, w_inv = b["w_swaps"], b["w_inv_swaps"]
    ext_s, dt = b["ext_scale"], b["dtype"]
    for ax in range(3):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = cone_csrs[cp].n_pairs > 0, cone_csrs[cn].n_pairs > 0
        if not hp and not hn:
            continue
        mp_f = mp_src if w_sw[ax] is None else (mp_src @ w_sw[ax].T)
        loc_ax = np.zeros_like(loc_tgt)
        for cid_c, vu, uu, act in (
            (cp, b["v_pos"][ax], b["u_pos"][ax], hp),
            (cn, b["v_neg"][ax], b["u_neg"][ax], hn),
        ):
            if not act:
                continue
            csr, s_red = cone_csrs[cid_c], mp_f @ vu
            t_red = np.zeros((n_tgt, int(s_red.shape[1])), dt)
            c_t = b["c_signed_t"][cid_c]
            t_ids = np.repeat(np.arange(n_tgt, dtype=np.int32), np.diff(csr.starts))
            oc = np.argsort(csr.cid, kind="stable")
            cs_s, ts_s, ss_s = csr.cid[oc], t_ids[oc], csr.sbox[oc]
            uniq, g0s = np.unique(cs_s, return_index=True)
            g1s = np.append(g0s[1:], cs_s.size)
            for cv, g0, g1 in zip(uniq.tolist(), g0s.tolist(), g1s.tolist(),
                                  strict=True):
                np.add.at(t_red, ts_s[g0:g1], s_red[ss_s[g0:g1]] @ c_t[cv])
            loc_ax += ext_s * (t_red @ uu)
        loc_tgt += loc_ax if w_inv[ax] is None else (loc_ax @ w_inv[ax].T)

def _prepare_volumential_svd_bundle(
    ops: Any, ext_scale: float, dtype: np.dtype[Any]
) -> dict[str, Any]:
    """Convert a Volumential ``SVDOperators`` into signed host cone tables."""
    nm = int(ops.basis.n_modes)
    rows = np.arange(nm, dtype=np.int32)
    def _unpack(val: np.ndarray, col: np.ndarray) -> np.ndarray:
        dense = np.zeros((nm, nm), np.float64)
        for k in range(val.shape[0]):
            dense[rows, col[k]] += val[k]
        return np.ascontiguousarray(dense, np.float64)
    w_y = _unpack(ops.swap_z2y_val, ops.swap_z2y_col)
    w_x = _unpack(ops.swap_z2x_val, ops.swap_z2x_col)
    cone_offs = _canonical_list2_cone_tables_3d()[0]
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
            cores = su[:, :, None] * cp.c_quad[qids] * sv[:, None, :]
            cs_l.append(np.ascontiguousarray(cores.transpose(0, 2, 1), dtype))
    return {
        "w_swaps": (None, w_y, w_x), "w_inv_swaps": (None, w_y.T, w_x.T),
        "v_pos": tuple(vp), "v_neg": tuple(vn), "u_pos": tuple(up),
        "u_neg": tuple(un), "c_signed_t": tuple(cs_l),
        "ext_scale": float(ext_scale), "dtype": dtype,
    }

@lru_cache(maxsize=4)
def _ooc_cone_cid_remap(engine_kind: str) -> tuple[np.ndarray, ...]:
    """Build exact ``(6,)`` cone-local ``cid`` remapping LUTs for OOC engines."""
    dist_offs = _canonical_list2_cone_tables_3d()[0]
    if engine_kind == "exp_m2l":
        from volumential.fmm import exp_m2l as mod

        eng_offs = mod.canonical_list2_cone_tables()[0]
    else:
        from volumential.fmm.taylor_m2l import operators as mod

        eng_offs = mod.canonical_list2_cone_tables(dim=3)[0]
    return tuple(np.asarray(
        [{tuple(r): i for i, r in enumerate(eng_offs[c].tolist())}[tuple(r)]
         for r in dist_offs[c].tolist()], np.int32) for c in range(6))

def _load_svd_engine_fns(engine_kind: str) -> tuple[Any, Any, Any, Any]:
    """Return ``(build_basis, eval_basis, build_m2m, build_svd)`` for engine."""
    if engine_kind in ("multipole_cpu", "legendre"):
        from volumential.fmm.taylor_m2l import legendre_basis as lb

        return (lb.build_legendre_basis, lb.eval_legendre_basis,
                lb.build_legendre_octant_m2m, lb.build_legendre_svd_operators)
    if engine_kind == "taylor_svd":
        from volumential.fmm.taylor_m2l import basis as tb, operators as to

        return (tb.build_taylor_basis, tb.eval_taylor_basis,
                tb.build_taylor_octant_m2m, to.build_svd_operators)
    from volumential.fmm.taylor_m2l import rsr_m2m as rm

    return (rm.build_so3_basis, rm.eval_so3_basis,
            lambda p, k, pb: rm.build_rsr_dense_octant_m2m(
                rm.build_rsr_m2m_operators(p, p, kind=k, param_child=pb)),
            rm.build_so3_svd_operators)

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
        self.wh_signs = _walsh_hadamard_8(self.real_dtype)
        self._ooc_ops: Any | None = None
        if res in ("exp_m2l", "taylor_m2l"):
            from volumential.fmm.ooc_far_field import _HierarchicalLevelOperators

            self._ooc_ops = _HierarchicalLevelOperators(
                engine_kind=res, dim=3, kernel_type=kt,  # type: ignore[arg-type]
                kappa=self.param if kt == "yukawa" else 0.0, order=self.order,
                tol=self.tol, root_extent=self.root_extent,
                quad_order=self.quad_order, dtype=self.real_dtype,
                use_native_c=self.use_native_c,
            )
        self._p2m_l2p_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._m2m_cache: dict[int, Any] = {}
        self._svd_cache: dict[int, dict[str, Any]] = {}
        self._parsed_taylor: Any | None = None

    def _get_parsed_taylor(self) -> Any:
        """Lazily construct pure-NumPy ``ParsedTaylorKernel``."""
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
        """Build the 3D basis object at box extent *b_l*."""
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
            xi = 0.5 * leggauss(self.quad_order)[0]
            gx, gy, gz = np.meshgrid(xi, xi, xi, indexing="ij")
            bas = self._build_basis(self.root_extent * (0.5 ** int(level)))
            bm = _load_svd_engine_fns(self.engine_kind)[1](
                bas, gx.ravel(), gy.ravel(), gz.ravel()
            )
            self._p2m_l2p_cache[level] = (
                np.ascontiguousarray(bm, self.real_dtype),
                np.ascontiguousarray(bm.T, self.real_dtype),
            )
        return self._p2m_l2p_cache[level]

    def _get_m2m_data(
        self, child_level: int
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Return ``(t_m2m (n_modes, n_modes), parities, parity_groups)``."""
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
        return np.ascontiguousarray(leaf_weights @ self.get_p2m_l2p(level)[0],
                                    self.dtype)

    def apply_l2p(self, leaf_locals: np.ndarray, level: int) -> np.ndarray:
        """Apply L2P on ``(n_boxes, n_modes) -> (n_boxes, q^3)``."""
        return np.ascontiguousarray(leaf_locals @ self.get_p2m_l2p(level)[1],
                                    self.dtype)

    def apply_complete_morton(
        self, data: np.ndarray, child_level: int, *, upward: bool
    ) -> np.ndarray:
        """Apply 8x Walsh-Hadamard M2M (``upward=True``) or L2L on Morton blocks."""
        t_m2m, _, groups = self._get_m2m_data(child_level)
        if upward:
            np_ = int(data.shape[0]) // 8
            wh = np.einsum("kc,pcm->pkm", self.wh_signs,
                           data.reshape((np_, 8, self.n_modes))[:, ::-1, :],
                           optimize=True)
            out = np.zeros((np_, self.n_modes), self.dtype)
            for go, rows in enumerate(groups):
                for gi, cols in enumerate(groups):
                    if rows.size and cols.size:
                        out[:, rows] += (
                            wh[:, gi ^ go, cols] @ t_m2m[np.ix_(rows, cols)].T
                        )
            return out
        np_ = int(data.shape[0])
        wh = np.zeros((np_, 8, self.n_modes), self.dtype)
        for gi, cols in enumerate(groups):
            for go, rows in enumerate(groups):
                if rows.size and cols.size:
                    wh[:, gi ^ go, cols] = (
                        data[:, rows] @ t_m2m[np.ix_(rows, cols)]
                    )
        ch = np.einsum("kc,pkm->pcm", self.wh_signs, wh, optimize=True)
        return np.ascontiguousarray(
            ch[:, ::-1, :].reshape((np_ * 8, self.n_modes)), self.dtype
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
        """Build or fetch cached 6-cone SVD M2L operator bundle for *level*."""
        if level not in self._svd_cache:
            b_l = self.root_extent * (0.5 ** int(level))
            pk = self._get_parsed_taylor()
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
            from volumential.fmm.ooc_far_field import _ConeCSRChunk

            rm = _ooc_cone_cid_remap(self.engine_kind)
            ooc = tuple(_ConeCSRChunk(
                c.starts, c.sbox,
                np.ascontiguousarray(rm[i][c.cid], np.int32) if c.n_pairs else c.cid,
                c.n_pairs,
            ) for i, c in enumerate(cone_csrs))
            self._ooc_ops.apply_m2l_brick(mp_src, ooc, loc_tgt, level)
            return
        _apply_svd_cone_m2l(mp_src, cone_csrs, loc_tgt, self._get_svd_bundle(level))
