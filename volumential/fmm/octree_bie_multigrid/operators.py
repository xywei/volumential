# SPDX-License-Identifier: MIT
"""Scalar, vector, anisotropic patch, and hypersingular surface BIE operators."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from scipy import sparse as sps
from scipy.spatial import KDTree

from volumential.fmm._bie_common.dispatch import as_f64
from volumential.fmm._bie_common.quadrature import (
    build_polar_sinh_rule,
    cached_leggauss,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
    native_c_omg_bie_kernel as _get_mg_loopty_kernel,
    rows_view as _mg_rows_view,
    set_omg_omp_threads as _set_mg_omp_threads,
)
from volumential.fmm._surface_bie_kernels import (
    native_c_surface_bie_kernel as _surface_bie_loopty_kernel,
)
from volumential.fmm.adaptive_native_fmm import AdaptiveNativeFMM
from volumential.fmm.classical_kernels_native import AdaptiveStokes3DFMM
from volumential.fmm.compressed_bbq import IntrinsicPatchSurface
from volumential.fmm.fast_surface_bie import _FAMILY_TO_CODE as _FAST_FAMILY_TO_CODE
from volumential.fmm.nonclassical_pde_fmm import (
    NonClassicalPDESpec,
    make_anisotropic_diffusion_pde,
)
from volumential.fmm.octree_bie_multigrid._factories import (
    build_hypersingular_multigrid,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _SCALAR_FAMILY_CODES,
    _aniso_inv_and_pref,
    _build_bsr_from_box_pairs,
    _vec_far_constants,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
    eval_multigrid_vec_dl_kernel,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.meshes import (
    TriangularSurfaceMesh,
    _eval_curved_tri_with_tangents,
    _fe_triangle_basis_and_grad,
    _tri_tensor_gl_rule,
    _triangle_closest_point_uv,
    _triangle_duffy_self_nodes,
    _triangle_dunavant_rule,
    _triangle_lagrange_eval,
    _triangle_near_singular_sinh_nodes,
)
from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid
from volumential.fmm.octree_bie_multigrid.topology import (
    _connected_components_from_adj,
)
from volumential.fmm.octree_bie_multigrid.types import (
    _VECTOR_MG_FAMILIES,
    MatvecBackendMode,
    MultigridKernelSpec,
    OctreeMultigridConfig,
    _mg_arr_f64,
    _mg_arr_i64,
    _mg_arr_val,
)


def _detect_close_sheet_pairs_and_mismatch(
    mesh: TriangularSurfaceMesh, near_adj: list[list[int]], ndf: float,
) -> tuple[list[list[int]], set[tuple[int, int]], np.ndarray, float, float]:
    tv = mesh.vertices[mesh.triangles]
    ctrs = np.mean(tv, axis=1)
    rads = np.max(np.linalg.norm(tv - ctrs[:, None, :], axis=2), axis=1)
    if mesh.n_triangles <= 1:
        return near_adj, set(), rads, float("inf"), 0.0
    nr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    tn = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-30)
    adjs = [set(nb) for nb in near_adj]
    ts = [set(nb) for nb in mesh.touching_neighbors]
    sf = max(float(ndf), 1.35)
    cands = KDTree(ctrs).query_pairs(
        r=sf * 2.0 * float(np.max(rads)), output_type="ndarray",
    )
    nsp: set[tuple[int, int]] = set()
    mgr, oppt, nq = float("inf"), {}, int(mesh.ref_uv.shape[0])
    if cands.size > 0:
        ci, cj = cands[:, 0], cands[:, 1]
        cd = np.linalg.norm(ctrs[ci] - ctrs[cj], axis=1)
        kp = cd < sf * (rads[ci] + rads[cj])
        for tik, tjk, cdk in zip(ci[kp], cj[kp], cd[kp], strict=True):
            ti, tj = int(tik), int(tjk)
            if tj in ts[ti]:
                continue
            ri, rj = max(float(rads[ti]), 1e-30), max(float(rads[tj]), 1e-30)
            if ndf > 0.0 and cdk < float(ndf) * (ri + rj):
                adjs[ti].add(tj)
                adjs[tj].add(ti)
            if cdk > 1.35 * (ri + rj):
                continue
            vi, vj = tv[ti], tv[tj]
            dij = _triangle_closest_point_uv(ctrs[ti], vj[0], vj[1], vj[2])[2]
            dji = _triangle_closest_point_uv(ctrs[tj], vi[0], vi[1], vi[2])[2]
            for st, dt_, dc, rd, vd in (
                (ti, tj, dij, rj, vj), (tj, ti, dji, ri, vi),
            ):
                dm = dc
                if dc < 1.1 * rd:
                    dm = min(dm, *(
                        _triangle_closest_point_uv(pt, vd[0], vd[1], vd[2])[2]
                        for pt in mesh.nodes[st * nq : (st + 1) * nq]
                    ))
                if dm < 0.45 * rd:
                    adjs[st].add(dt_)
                    nsp.add((st, dt_))
            if float(np.dot(tn[ti], tn[tj])) < -0.5:
                rl, dg = min(ri, rj), min(dij, dji)
                if dg < 0.1 * rl:
                    mgr = min(mgr, dg / rl)
                    dc = ctrs[ti] - ctrs[tj]
                    for tid, no, rc in ((ti, tn[tj], ri), (tj, tn[ti], rj)):
                        off = (
                            float(np.linalg.norm(dc - float(np.dot(dc, no)) * no))
                            / rc
                        )
                        oppt[tid] = min(oppt.get(tid, float("inf")), off)
    mm = float(np.median(list(oppt.values()))) if oppt else 0.0
    if mgr < 0.05 and mm > 0.15:
        warnings.warn(
            f"Mismatched opposing meshes across a thin gap detected "
            f"(min gap/radius={mgr:.3e}, median tangential "
            f"centroid offset/radius={mm:.2f}).",
            UserWarning, stacklevel=3,
        )
    return [sorted(s) for s in adjs], nsp, rads, mgr, mm


def _init_tri_bie_blocks(
    mesh: TriangularSurfaceMesh, nc: int, dt: np.dtype[Any],
    n_duffy_gl: int, near_subdiv_gl: int, ndf: float,
    dof_weights: np.ndarray, symmetrize: bool,
    row_eval: Callable[
        [np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray
    ],
    near_py: Callable[
        [np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray
    ],
    near_c: Callable[
        [list[int], list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        np.ndarray | None,
    ],
) -> tuple[
    list[np.ndarray], dict[tuple[int, int], np.ndarray],
    tuple[tuple[int, ...], ...], float, float,
]:
    nq, nt, bs = mesh.n_q, mesh.n_triangles, nc * mesh.n_q
    duffy = [
        (ud, wd, _triangle_lagrange_eval(mesh.ref_uv, ud))
        for a in range(nq)
        for ud, wd in [_triangle_duffy_self_nodes(
            float(mesh.ref_uv[a, 0]), float(mesh.ref_uv[a, 1]), n_duffy_gl,
        )]
    ]
    uvh, wh = _tri_tensor_gl_rule(near_subdiv_gl)
    lhi, nh = as_f64(_triangle_lagrange_eval(mesh.ref_uv, uvh)), int(uvh.shape[0])
    hix, hin, hiw = np.empty((nt, nh, 3)), np.empty((nt, nh, 3)), np.empty((nt, nh))
    for ti in range(nt):
        xh, nh_, jh = mesh.eval_curved_tri(ti, uvh)
        hix[ti], hin[ti], hiw[ti] = xh, nh_, jh * wh
    sblks = []
    for ti in range(nt):
        xt, blk = mesh.nodes[ti * nq : (ti + 1) * nq], np.zeros((bs, bs), dtype=dt)
        for a, (ud, wd, ld) in enumerate(duffy):
            xs, ns, js = mesh.eval_curved_tri(ti, ud)
            r = row_eval(xt[a : a + 1], xs, ns, js * wd, ld)
            if nc == 1:
                blk[a, :] = r
            else:
                blk[nc * a : nc * a + nc, :] = r
        sblks.append(blk)
    nadj, nsp, rads, mgr, mm = _detect_close_sheet_pairs_and_mismatch(
        mesh, [list(mesh.touching_neighbors[i]) for i in range(nt)], ndf,
    )
    adj_t = tuple(tuple(nb) for nb in nadj)
    pt = [ti for ti in range(nt) for _ in adj_t[ti]]
    ps = [tj for ti in range(nt) for tj in adj_t[ti]]
    nblks: dict[tuple[int, int], np.ndarray] = {}
    on = near_c(pt, ps, hix, hin, hiw, lhi) if pt else None
    if on is not None:
        for pi in range(len(pt)):
            nblks[(pt[pi], ps[pi])] = on[pi]
    else:
        for ti in range(nt):
            xt = mesh.nodes[ti * nq : (ti + 1) * nq]
            for tj in adj_t[ti]:
                nblks[(ti, tj)] = near_py(xt, hix[tj], hin[tj], hiw[tj], lhi)
    if nsp:
        tv = mesh.vertices[mesh.triangles]
        for ti, tj in sorted(nsp):
            blk = nblks[(ti, tj)].copy()
            rj, (v0, v1, v2) = max(float(rads[tj]), 1e-30), tv[tj]
            xt = mesh.nodes[ti * nq : (ti + 1) * nq]
            for a in range(nq):
                us, vs, da = _triangle_closest_point_uv(xt[a], v0, v1, v2)
                if da >= 0.45 * rj:
                    continue
                tg = (da / rj) < 0.05
                uvs, ws = _triangle_near_singular_sinh_nodes(
                    us, vs, da, v0, v1, v2, n_r=12 if tg else 9, n_t=12 if tg else 8,
                )
                xs, ns, js = mesh.eval_curved_tri(tj, uvs)
                r = row_eval(
                    xt[a : a + 1], xs, ns, js * ws,
                    _triangle_lagrange_eval(mesh.ref_uv, uvs),
                )
                if nc == 1:
                    blk[a, :] = r
                else:
                    blk[nc * a : nc * a + nc, :] = r
            nblks[(ti, tj)] = blk
    if symmetrize:
        sw = np.sqrt(np.maximum(dof_weights, 1e-30))
        isw = 1.0 / sw
        for ti, blk in enumerate(sblks):
            sl = slice(ti * bs, (ti + 1) * bs)
            b_ = (sw[sl, None] * blk) * isw[None, sl]
            sblks[ti] = (isw[sl, None] * (0.5 * (b_ + b_.T))) * sw[None, sl]
        vis: set[tuple[int, int]] = set()
        for (ti, tj), bij in list(nblks.items()):
            if (ti, tj) in vis or (tj, ti) not in nblks:
                continue
            si, sj = slice(ti * bs, (ti + 1) * bs), slice(tj * bs, (tj + 1) * bs)
            avg = 0.5 * (
                (sw[si, None] * bij) * isw[None, sj]
                + ((sw[sj, None] * nblks[(tj, ti)]) * isw[None, si]).T
            )
            nblks[(ti, tj)] = (isw[si, None] * avg) * sw[None, sj]
            nblks[(tj, ti)] = (isw[sj, None] * avg.T) * sw[None, si]
            vis.update(((ti, tj), (tj, ti)))
    return sblks, nblks, adj_t, mgr, mm


def _build_tri_delta_bsr(
    nt: int, adj: tuple[tuple[int, ...], ...], sblks: list[np.ndarray],
    nblks: dict[tuple[int, int], np.ndarray],
    sfn: Callable[[int, int], np.ndarray], bs: int, dt: Any,
) -> sps.bsr_matrix:
    tg, sr, bl = [], [], []
    for ti in range(nt):
        tg.append(ti)
        sr.append(ti)
        bl.append(sblks[ti] - sfn(ti, ti))
        for tj in adj[ti]:
            tg.append(ti)
            sr.append(tj)
            bl.append(nblks[(ti, tj)] - sfn(ti, tj))
    return _build_bsr_from_box_pairs(
        np.asarray(bl, dtype=dt), np.asarray(tg, np.int64),
        np.asarray(sr, np.int64), nt, nt, bs, bs,
    )


def _patch_dense_near(
    mat: np.ndarray, nt: int, bs: int, adj: tuple[tuple[int, ...], ...],
    sblks: list[np.ndarray], nblks: dict[tuple[int, int], np.ndarray], alpha: Any,
) -> np.ndarray:
    for ti in range(nt):
        si = slice(ti * bs, (ti + 1) * bs)
        mat[si, si] = sblks[ti]
        for tj in adj[ti]:
            mat[si, slice(tj * bs, (tj + 1) * bs)] = nblks[(ti, tj)]
    np.fill_diagonal(mat, mat.diagonal() + alpha)
    return mat


class TriangularSurfaceBIEOperator:
    """High-order scalar BIE operator on an unstructured triangular mesh."""

    def __init__(
        self, mesh: TriangularSurfaceMesh, spec: MultigridKernelSpec, *,
        alpha: complex | float = -0.5, beta: complex | float = 1.0,
        gamma: complex | float = 0.0, n_duffy_gl: int = 8,
        near_subdiv_gl: int = 6, near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto", fmm_tol: float = 1e-8,
        symmetrize: bool = False, use_compiled_c: bool = True, n_threads: int = 0,
    ) -> None:
        self.mesh, self.spec = mesh, spec
        self.alpha, self.beta, self.gamma = (
            complex(alpha), complex(beta), complex(gamma),
        )
        self.is_complex = bool(
            spec.is_complex or self.alpha.imag or self.beta.imag or self.gamma.imag
        )
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.n_nodes, self.n_triangles, self.n_q = (
            mesh.n_nodes, mesh.n_triangles, mesh.n_q,
        )
        self.matvec_backend: MatvecBackendMode = matvec_backend
        self.fmm_tol, self.n_threads = float(fmm_tol), int(n_threads)
        self.symmetrize = bool(symmetrize and not self.is_complex)
        bv: Any = self.beta if self.is_complex else float(self.beta.real)
        gv: Any = self.gamma if self.is_complex else float(self.gamma.real)
        lib = (
            _get_mg_compiled_lib()
            if (use_compiled_c and spec.family in _SCALAR_FAMILY_CODES
                and self.n_triangles > 0) else None
        )

        def _ek(xt: np.ndarray, xs: np.ndarray, ns: np.ndarray) -> np.ndarray:
            o = np.zeros((xt.shape[0], xs.shape[0]), dtype=self.dtype)
            if abs(self.beta) > 0.0:
                o += bv * eval_multigrid_dl_kernel(xt, xs, ns, spec)
            if abs(self.gamma) > 0.0:
                o += gv * eval_multigrid_sl_kernel(xt, xs, spec)
            return o

        def _nc(
            pt: list[int], ps: list[int], hx: np.ndarray, hn: np.ndarray,
            hw: np.ndarray, lh: np.ndarray,
        ) -> np.ndarray | None:
            if lib is None:
                return None
            ai, ap = (
                _aniso_inv_and_pref(spec)
                if spec.family == "anisotropic_diffusion" else (None, 0.0)
            )
            on = np.empty((len(pt), self.n_q, self.n_q), dtype=self.dtype)
            lib.mg_eval_tri_near_pairs_f64(
                _SCALAR_FAMILY_CODES[spec.family], float(spec.param), bv, gv,
                len(pt), self.n_q, int(lh.shape[0]),
                _mg_arr_i64(np.asarray(pt, np.int64)),
                _mg_arr_i64(np.asarray(ps, np.int64)), _mg_arr_f64(mesh.nodes),
                _mg_arr_f64(hx), _mg_arr_f64(hn), _mg_arr_f64(hw), _mg_arr_f64(lh),
                _mg_arr_val(on, self.is_complex), self.n_threads,
                a_inv=ai, aniso_pref=ap,
            )
            return on

        (
            self.self_blocks, self.near_blocks, self._near_adj,
            self.min_close_sheet_gap_ratio, self.close_sheet_mesh_mismatch_ratio,
        ) = _init_tri_bie_blocks(
            mesh, 1, self.dtype, n_duffy_gl, near_subdiv_gl, near_distance_factor,
            mesh.quad_weights, self.symmetrize,
            lambda xt, xs, ns, jw, ls: (_ek(xt, xs, ns)[0] * jw) @ ls,
            lambda xt, xs, ns, hw, lh: (_ek(xt, xs, ns) * hw[None, :]) @ lh, _nc,
        )
        self.element_offsets = (
            np.arange(self.n_triangles + 1, dtype=np.int64) * self.n_q
        )
        self._dense_mat: np.ndarray | None = None
        self._delta_near_bsr: sps.bsr_matrix | None = None
        self._fmm: AdaptiveNativeFMM | None = None
        self._x_c, self._y_c, self._z_c = (
            as_f64(mesh.nodes[:, k]) for k in range(3)
        )
        self._nx_c, self._ny_c, self._nz_c = (
            as_f64(mesh.normals[:, k]) for k in range(3)
        )
        npf = self.n_triangles
        if npf > 256:
            npf = next((
                npf // d for d in range(max(2, npf // 256), npf + 1)
                if npf % d == 0 and (npf // d) <= 256
            ), 1)
        self._fd_n_p, self._fd_n_b = int(npf), int(self.n_nodes // npf)
        self._fd_far_src = _mg_rows_view(
            np.tile(np.arange(self._fd_n_p, dtype=np.int32), self._fd_n_p),
            offsets=np.arange(self._fd_n_p + 1, dtype=np.int32) * self._fd_n_p,
        )
        if matvec_backend == "fmm" and not self.is_complex and spec.family in (
            "laplace", "yukawa",
        ):
            self._delta_near_bsr = self._build_delta_near_bsr()
            self._fmm = AdaptiveNativeFMM(
                mesh.nodes, kernel=spec.family, tol=self.fmm_tol,
                kappa=float(spec.param), normalization="green", layout="Nxd",
            )
        elif matvec_backend == "dense" or (
            matvec_backend == "auto" and self.n_nodes <= 4096
        ):
            av: Any = self.alpha if self.is_complex else float(self.alpha.real)
            self._dense_mat = _patch_dense_near(
                _ek(mesh.nodes, mesh.nodes, mesh.normals)
                * mesh.quad_weights[None, :],
                self.n_triangles, self.n_q, self._near_adj,
                self.self_blocks, self.near_blocks, av,
            )
        else:
            self._delta_near_bsr = self._build_delta_near_bsr()

    def _smooth_block(self, ti: int, tj: int) -> np.ndarray:
        nq = self.n_q
        si, sj = slice(ti * nq, (ti + 1) * nq), slice(tj * nq, (tj + 1) * nq)
        k = np.zeros((nq, nq), dtype=self.dtype)
        if abs(self.beta) > 0.0:
            bv: Any = self.beta if self.is_complex else float(self.beta.real)
            k += bv * eval_multigrid_dl_kernel(
                self.mesh.nodes[si], self.mesh.nodes[sj],
                self.mesh.normals[sj], self.spec,
            )
        if abs(self.gamma) > 0.0:
            gv: Any = self.gamma if self.is_complex else float(self.gamma.real)
            k += gv * eval_multigrid_sl_kernel(
                self.mesh.nodes[si], self.mesh.nodes[sj], self.spec,
            )
        return k * self.mesh.quad_weights[sj][None, :]

    def _build_delta_near_bsr(self) -> sps.bsr_matrix:
        return _build_tri_delta_bsr(
            self.n_triangles, self._near_adj, self.self_blocks, self.near_blocks,
            self._smooth_block, self.n_q, self.dtype,
        )

    def matvec(self, x: np.ndarray, *, n_threads: int = 0) -> np.ndarray:
        """Apply ``(alpha I + beta D + gamma S) x`` on the triangular mesh."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr) and not self.is_complex:
            return self.matvec(np.real(arr), n_threads=n_threads) + 1j * self.matvec(
                np.imag(arr), n_threads=n_threads,
            )
        vec = arr.astype(self.dtype, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        av: Any = self.alpha if self.is_complex else float(self.alpha.real)
        bv: Any = self.beta if self.is_complex else float(self.beta.real)
        gv: Any = self.gamma if self.is_complex else float(self.gamma.real)
        sw = vec * self.mesh.quad_weights
        assert self._delta_near_bsr is not None
        if self._fmm is not None:
            sw64 = as_f64(sw)
            chg = (
                as_f64(float(self.gamma.real) * sw64)
                if abs(self.gamma) > 0 else None
            )
            dip = (
                as_f64((float(self.beta.real) * sw64[:, None] * self.mesh.normals).T)
                if abs(self.beta) > 0 else None
            )
            return (
                av * vec + self._fmm.evaluate(charges=chg, dipoles=dip, pg=1).pot
                + (self._delta_near_bsr @ vec)
            )
        can_fd, np_, nb = (
            self.spec.family in _FAST_FAMILY_TO_CODE, self._fd_n_p, self._fd_n_b,
        )
        geom = {
            "far_src": self._fd_far_src, "px": self._x_c.reshape(np_, nb),
            "py": self._y_c.reshape(np_, nb), "pz": self._z_c.reshape(np_, nb),
            "nx": self._nx_c.reshape(np_, nb), "ny": self._ny_c.reshape(np_, nb),
            "nz": self._nz_c.reshape(np_, nb), "param": float(self.spec.param),
        }
        if can_fd and not self.is_complex:
            o2 = np.empty((np_, nb))
            _set_mg_omp_threads(int(n_threads))
            _surface_bie_loopty_kernel(
                "far_direct_apply_real", "<f8",
                parallel=(int(n_threads) != 1 and np_ >= 16),
                is_yukawa=(self.spec.family == "yukawa"),
            )(
                sw=as_f64(sw).reshape(np_, nb), beta_dl=float(self.beta.real),
                gamma_sl=float(self.gamma.real), out=o2, **geom,
            )
            out = av * vec + o2.ravel()
        elif can_fd and self.spec.family == "helmholtz":
            ore, oim = np.empty((np_, nb)), np.empty((np_, nb))
            _set_mg_omp_threads(int(n_threads))
            _surface_bie_loopty_kernel(
                "far_direct_apply_helmholtz", "<f8",
                parallel=(int(n_threads) != 1 and np_ >= 16),
            )(
                sw_re=as_f64(sw.real).reshape(np_, nb),
                sw_im=as_f64(sw.imag).reshape(np_, nb),
                beta_re=float(self.beta.real), beta_im=float(self.beta.imag),
                gamma_re=float(self.gamma.real), gamma_im=float(self.gamma.imag),
                out_re=ore, out_im=oim, **geom,
            )
            out = av * vec + (ore.ravel() + 1j * oim.ravel())
        else:
            out = av * vec
            for i0 in range(0, self.n_nodes, 512):
                xt = self.mesh.nodes[i0 : i0 + 512]
                if abs(self.beta) > 0.0:
                    out[i0 : i0 + 512] += bv * (
                        eval_multigrid_dl_kernel(
                            xt, self.mesh.nodes, self.mesh.normals, self.spec,
                        ) @ sw
                    )
                if abs(self.gamma) > 0.0:
                    out[i0 : i0 + 512] += gv * (
                        eval_multigrid_sl_kernel(xt, self.mesh.nodes, self.spec) @ sw
                    )
        return out + self._delta_near_bsr @ vec

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None, *,
        use_mesh_connectivity: bool = True,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
            nodes=self.mesh.nodes, normals=self.mesh.normals,
            weights=self.mesh.quad_weights, spec=self.spec, alpha=self.alpha,
            beta=self.beta, gamma=self.gamma, element_offsets=self.element_offsets,
            self_blocks=self.self_blocks, near_blocks=self.near_blocks,
            config=config, fine_matvec=self.matvec,
            delta_near_bsr=self._delta_near_bsr,
            element_neighbors=(
                self.mesh.touching_neighbors if use_mesh_connectivity else None
            ),
            surface_component_ids=surface_component_ids,
        )


class TriangularVectorSurfaceBIEOperator:
    """High-order 3D vector BIE operator on an unstructured triangular mesh."""

    def __init__(
        self, mesh: TriangularSurfaceMesh, spec: MultigridKernelSpec, *,
        alpha: float = -0.5, beta: float = 1.0, gamma: float = 0.0,
        rank1_normal_alpha: float = 0.0, n_duffy_gl: int = 6,
        near_subdiv_gl: int = 5, near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto", fmm_tol: float = 1e-8,
        symmetrize: bool = False, use_compiled_c: bool = True, n_threads: int = 0,
    ) -> None:
        if not spec.is_vector:
            raise ValueError(
                f"Vector BIE requires {sorted(_VECTOR_MG_FAMILIES)}, "
                f"got {spec.family!r}"
            )
        self.mesh, self.spec = mesh, spec
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)
        self.rank1_normal_alpha = float(rank1_normal_alpha)
        self.is_complex, self.dtype = False, np.dtype(np.float64)
        self.n_components, self.n_nodes = 3, mesh.n_nodes
        self.n_dofs, self.n_triangles, self.n_q = (
            3 * mesh.n_nodes, mesh.n_triangles, mesh.n_q,
        )
        self.matvec_backend: MatvecBackendMode = matvec_backend
        self.fmm_tol, self.symmetrize = float(fmm_tol), bool(symmetrize)
        self.use_compiled_c, self.n_threads = bool(use_compiled_c), int(n_threads)
        self.dof_weights = np.repeat(mesh.quad_weights, 3)
        n3, nt = 3 * self.n_q, self.n_triangles
        lib = _get_mg_compiled_lib() if (use_compiled_c and nt > 0) else None

        def _ek(xt: np.ndarray, xs: np.ndarray, ns: np.ndarray) -> np.ndarray:
            o = np.zeros((xt.shape[0], xs.shape[0], 3, 3), dtype=np.float64)
            if abs(self.beta) > 0.0:
                o += self.beta * eval_multigrid_vec_dl_kernel(xt, xs, ns, spec)
            if abs(self.gamma) > 0.0:
                o += self.gamma * eval_multigrid_vec_sl_kernel(xt, xs, spec)
            return o

        def _nc(
            pt: list[int], ps: list[int], hx: np.ndarray, hn: np.ndarray,
            hw: np.ndarray, lh: np.ndarray,
        ) -> np.ndarray | None:
            if lib is None:
                return None
            on, is_st = np.empty((len(pt), n3, n3)), spec.family == "stokes"
            mu = spec.viscosity if is_st else spec.shear_modulus
            lib.mg_eval_vec_tri_near_pairs_f64(
                0 if is_st else 1, float(mu), float(spec.poisson_ratio),
                self.beta, self.gamma, len(pt), self.n_q, int(lh.shape[0]),
                _mg_arr_i64(np.asarray(pt, np.int64)),
                _mg_arr_i64(np.asarray(ps, np.int64)), _mg_arr_f64(mesh.nodes),
                _mg_arr_f64(hx), _mg_arr_f64(hn), _mg_arr_f64(hw), _mg_arr_f64(lh),
                _mg_arr_f64(on), self.n_threads,
            )
            return on

        (
            self.self_blocks, self.near_blocks, self._near_adj,
            self.min_close_sheet_gap_ratio, self.close_sheet_mesh_mismatch_ratio,
        ) = _init_tri_bie_blocks(
            mesh, 3, self.dtype, n_duffy_gl, near_subdiv_gl, near_distance_factor,
            self.dof_weights, self.symmetrize,
            lambda xt, xs, ns, jw, lm: np.einsum(
                "hij,hb->ibj", _ek(xt, xs, ns)[0] * jw[:, None, None], lm,
            ).reshape(3, n3),
            lambda xt, xs, ns, hw, lh: np.einsum(
                "ahij,hb->aibj", _ek(xt, xs, ns) * hw[None, :, None, None], lh,
            ).reshape(n3, n3),
            _nc,
        )
        self.element_offsets = np.arange(nt + 1, dtype=np.int64) * self.n_q
        comps = _connected_components_from_adj(nt, mesh.touching_neighbors)
        tc = np.empty(nt, dtype=np.int64)
        for cid, c in enumerate(comps):
            tc[c] = cid
        self.n_surface_components = len(comps)
        self.node_component_ids = np.repeat(tc, self.n_q)
        self._comp_normal_t = np.zeros((len(comps), self.n_dofs))
        self._comp_normal_sw = np.zeros((len(comps), self.n_dofs))
        for cid in range(len(comps)):
            m, nc_a = self.node_component_ids == cid, np.zeros((self.n_nodes, 3))
            nc_a[m] = mesh.normals[m]
            self._comp_normal_t[cid] = nc_a.reshape(self.n_dofs)
            self._comp_normal_sw[cid] = (
                nc_a * mesh.quad_weights[:, None]
            ).reshape(self.n_dofs)
        self._xyz_c, self._nrm_c = as_f64(mesh.nodes), as_f64(mesh.normals)
        self._delta_near_bsr = self._build_delta_near_bsr()
        self._dense_mat: np.ndarray | None = None
        self._stokes_fmm: AdaptiveStokes3DFMM | None = None
        if (
            spec.family == "navier_elasticity"
            and abs(self.beta) > 0.0 and abs(self.gamma) == 0.0
        ):
            dc = np.zeros((self.n_nodes, 3, 3))
            for cid in range(self.n_surface_components):
                m = self.node_component_ids == cid
                wc = np.where(m, mesh.quad_weights, 0.0)
                for k in range(3):
                    ek = np.zeros((self.n_nodes, 3))
                    ek[m, k] = 1.0
                    rs = (
                        self._eval_far_direct(
                            ek * wc[:, None], beta=self.beta, gamma=0.0,
                            n_threads=self.n_threads,
                        ) + (self._delta_near_bsr @ ek.ravel())
                    ).reshape(self.n_nodes, 3)
                    tk = np.zeros(3)
                    tk[k] = -0.5 * self.beta
                    dc[m, :, k] = tk[None, :] - rs[m]
            for ti, blk in enumerate(self.self_blocks):
                for a in range(self.n_q):
                    blk[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] += dc[
                        ti * self.n_q + a
                    ]
            self._delta_near_bsr = self._build_delta_near_bsr()
        if matvec_backend == "fmm" and spec.family == "stokes":
            self._stokes_fmm = AdaptiveStokes3DFMM(
                mesh.nodes, tol=self.fmm_tol, viscosity=float(spec.viscosity),
                layout="Nxd",
            )
        elif matvec_backend == "dense" or (
            matvec_backend == "auto" and self.n_dofs <= 2400
        ):
            mat = _patch_dense_near(
                (_ek(mesh.nodes, mesh.nodes, mesh.normals)
                 * mesh.quad_weights[None, :, None, None])
                .transpose(0, 2, 1, 3).reshape(self.n_dofs, self.n_dofs),
                nt, n3, self._near_adj, self.self_blocks, self.near_blocks,
                self.alpha,
            )
            if abs(self.rank1_normal_alpha) > 0.0:
                mat += self.rank1_normal_alpha * (
                    self._comp_normal_t.T @ self._comp_normal_sw
                )
            self._dense_mat = mat

    def _eval_far_direct(
        self, sw_3: np.ndarray, *, beta: float, gamma: float, n_threads: int,
    ) -> np.ndarray:
        if self.use_compiled_c and _get_mg_compiled_lib() is not None:
            csl, kap, cd3, com2 = _vec_far_constants(self.spec, beta, gamma)
            o3 = np.empty((self.n_nodes, 3))
            _set_mg_omp_threads(n_threads)
            _get_mg_loopty_kernel(
                "vec_far_direct", "<f8",
                parallel=(n_threads != 1 and self.n_nodes >= 32),
            )(
                xyz=self._xyz_c, nrm=self._nrm_c, sw_vec=as_f64(sw_3),
                c_sl=csl, kap=kap, c_d3=cd3, c_om2=com2, out_vec=o3,
            )
            return o3.ravel()
        out = np.zeros(self.n_dofs)
        for i0 in range(0, self.n_nodes, 256):
            i1 = min(self.n_nodes, i0 + 256)
            xt, acc = self.mesh.nodes[i0:i1], np.zeros((i1 - i0, 3))
            if abs(beta) > 0.0:
                acc += beta * np.einsum(
                    "tsij,sj->ti", eval_multigrid_vec_dl_kernel(
                        xt, self.mesh.nodes, self.mesh.normals, self.spec,
                    ), sw_3,
                )
            if abs(gamma) > 0.0:
                acc += gamma * np.einsum(
                    "tsij,sj->ti", eval_multigrid_vec_sl_kernel(
                        xt, self.mesh.nodes, self.spec,
                    ), sw_3,
                )
            out[3 * i0 : 3 * i1] = acc.ravel()
        return out

    def _smooth_block(self, ti: int, tj: int) -> np.ndarray:
        nq, n3 = self.n_q, 3 * self.n_q
        si, sj = slice(ti * nq, (ti + 1) * nq), slice(tj * nq, (tj + 1) * nq)
        k = np.zeros((nq, nq, 3, 3))
        if abs(self.beta) > 0.0:
            k += self.beta * eval_multigrid_vec_dl_kernel(
                self.mesh.nodes[si], self.mesh.nodes[sj],
                self.mesh.normals[sj], self.spec,
            )
        if abs(self.gamma) > 0.0:
            k += self.gamma * eval_multigrid_vec_sl_kernel(
                self.mesh.nodes[si], self.mesh.nodes[sj], self.spec,
            )
        return (
            (k * self.mesh.quad_weights[None, sj, None, None])
            .transpose(0, 2, 1, 3).reshape(n3, n3)
        )

    def _build_delta_near_bsr(self) -> sps.bsr_matrix:
        return _build_tri_delta_bsr(
            self.n_triangles, self._near_adj, self.self_blocks, self.near_blocks,
            self._smooth_block, 3 * self.n_q, np.float64,
        )

    def matvec(self, x: np.ndarray, *, n_threads: int = 0) -> np.ndarray:
        """Apply ``(alpha I + beta D + gamma S + alpha_n N_1) x``."""
        vec = np.asarray(x, dtype=np.float64).reshape(self.n_dofs)
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        sw3 = vec.reshape(self.n_nodes, 3) * self.mesh.quad_weights[:, None]
        if self._stokes_fmm is not None:
            vt = self._stokes_fmm.evaluate(
                forces=as_f64((self.gamma * sw3).T) if abs(self.gamma) > 0 else None,
                doublets=as_f64((self.beta * sw3).T) if abs(self.beta) > 0 else None,
                normals=as_f64(self.mesh.normals.T) if abs(self.beta) > 0 else None,
                pg=1, include_pressure=False,
            ).vel
            assert vt is not None
            of = as_f64(vt.T).reshape(self.n_dofs)
        else:
            of = self._eval_far_direct(
                sw3, beta=self.beta, gamma=self.gamma,
                n_threads=int(n_threads) if n_threads > 0 else self.n_threads,
            )
        out = self.alpha * vec + of + (self._delta_near_bsr @ vec)
        if abs(self.rank1_normal_alpha) > 0.0:
            out = out + self.rank1_normal_alpha * (
                self._comp_normal_t.T @ (self._comp_normal_sw @ vec)
            )
        return out

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None, *,
        use_mesh_connectivity: bool = True,
        surface_component_ids: np.ndarray | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the 3D vector :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_vector_element_operator(
            nodes=self.mesh.nodes, normals=self.mesh.normals,
            weights=self.mesh.quad_weights, spec=self.spec, alpha=self.alpha,
            beta=self.beta, gamma=self.gamma, element_offsets=self.element_offsets,
            self_blocks=self.self_blocks, near_blocks=self.near_blocks,
            config=config, fine_matvec=self.matvec,
            delta_near_bsr=self._delta_near_bsr,
            element_neighbors=(
                self.mesh.touching_neighbors if use_mesh_connectivity else None
            ),
            surface_component_ids=(
                self.node_component_ids
                if surface_component_ids is None and self.n_surface_components > 1
                else surface_component_ids
            ),
            rank1_normal_alpha=self.rank1_normal_alpha,
            rank1_normal_vecs=(
                self._comp_normal_sw if abs(self.rank1_normal_alpha) > 0.0 else None
            ),
        )


class AnisotropicPatchBIEOperator:
    """High-order 2nd-kind conormal DLP BIE operator for 3D anisotropic diffusion."""

    def __init__(
        self, surface: IntrinsicPatchSurface, *,
        aniso_pde: NonClassicalPDESpec | None = None, alpha: float = -0.5,
        beta: float = 1.0, n_polar_r: int = 12, n_polar_theta: int = 12,
        q_near_upsample: int | None = None,
    ) -> None:
        self.surface = surface
        self.aniso_pde = (
            make_anisotropic_diffusion_pde() if aniso_pde is None else aniso_pde
        )
        self.spec = MultigridKernelSpec(
            family="anisotropic_diffusion", dim=3, param=0.0,
            aniso_pde=self.aniso_pde,
        )
        self.alpha, self.beta, self.is_complex = float(alpha), float(beta), False
        self.n_nodes, self.n_panels, self.n_b = (
            surface.n_nodes, surface.n_panels, surface.n_b,
        )
        q = surface.quad_order
        qu = max(q + 4, 10) if q_near_upsample is None else int(q_near_upsample)
        pg = surface.panel_nodes.reshape(self.n_panels, q, q, 3)
        gu, gv = np.meshgrid(surface.gl_x, surface.gl_x, indexing="ij")
        un, vn = gu.ravel(), gv.ravel()
        self.self_blocks = [
            np.zeros((self.n_b, self.n_b)) for _ in range(self.n_panels)
        ]
        for a in range(self.n_b):
            uq, vq, wq = build_polar_sinh_rule(
                float(un[a]), float(vn[a]), 0.0,
                n_rad=n_polar_r, n_ang=n_polar_theta,
            )
            lu, du = lagrange_1d_val_deriv(surface.gl_x, uq)
            lv, dv = lagrange_1d_val_deriv(surface.gl_x, vq)
            cq, nq, jq = eval_intrinsic_patch_chart_batched(pg, lu, du, lv, dv)
            l2 = (lu[:, :, None] * lv[:, None, :]).reshape(uq.size, self.n_b)
            for p in range(self.n_panels):
                kr = eval_multigrid_dl_kernel(
                    surface.panel_nodes[p, a : a + 1, :], cq[p], nq[p], self.spec,
                )[0]
                self.self_blocks[p][a, :] = self.beta * ((kr * (jq[p] * wq)) @ l2)
        xu, wu = cached_leggauss(qu)
        guu, gvu = np.meshgrid(xu, xu, indexing="ij")
        luh, duh = lagrange_1d_val_deriv(surface.gl_x, guu.ravel())
        lvh, dvh = lagrange_1d_val_deriv(surface.gl_x, gvu.ravel())
        ch, nh, jh = eval_intrinsic_patch_chart_batched(pg, luh, duh, lvh, dvh)
        l2h = (luh[:, :, None] * lvh[:, None, :]).reshape(guu.size, self.n_b)
        wh = jh * (wu[:, None] * wu[None, :]).ravel()[None, :]
        self.near_blocks = {
            (pi, pj): self.beta * (
                (eval_multigrid_dl_kernel(
                    surface.panel_nodes[pi], ch[pj], nh[pj], self.spec,
                ) * wh[pj][None, :]) @ l2h
            )
            for pi in range(self.n_panels) for pj in surface.touching_neighbors[pi]
        }
        self.element_offsets = (
            np.arange(self.n_panels + 1, dtype=np.int64) * self.n_b
        )
        self._dense_mat = (
            _patch_dense_near(
                self.beta * eval_multigrid_dl_kernel(
                    surface.nodes, surface.nodes, surface.normals, self.spec,
                ) * surface.quad_weights[None, :],
                self.n_panels, self.n_b, surface.touching_neighbors,
                self.self_blocks, self.near_blocks, self.alpha,
            )
            if self.n_nodes <= 4096 else None
        )

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``(alpha I + beta K_A^DL) x``."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr):
            return self.matvec(np.real(arr)) + 1j * self.matvec(np.imag(arr))
        vec = arr.astype(np.float64, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        out, sw, nb = self.alpha * vec, vec * self.surface.quad_weights, self.n_b
        for i0 in range(0, self.n_nodes, 512):
            out[i0 : i0 + 512] += self.beta * (
                eval_multigrid_dl_kernel(
                    self.surface.nodes[i0 : i0 + 512], self.surface.nodes,
                    self.surface.normals, self.spec,
                ) @ sw
            )
        for pi in range(self.n_panels):
            si = slice(pi * nb, (pi + 1) * nb)
            xt = self.surface.nodes[si]
            for pj, blk in ((pi, self.self_blocks[pi]), *(
                (q, self.near_blocks[(pi, q)])
                for q in self.surface.touching_neighbors[pi]
            )):
                sj = slice(pj * nb, (pj + 1) * nb)
                out[si] += blk @ vec[sj] - self.beta * (
                    eval_multigrid_dl_kernel(
                        xt, self.surface.nodes[sj], self.surface.normals[sj],
                        self.spec,
                    ) @ sw[sj]
                )
        return out

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
            nodes=self.surface.nodes, normals=self.surface.normals,
            weights=self.surface.quad_weights, spec=self.spec, alpha=self.alpha,
            beta=self.beta, gamma=0.0, element_offsets=self.element_offsets,
            self_blocks=self.self_blocks, near_blocks=self.near_blocks,
            config=config, fine_matvec=self.matvec,
            element_neighbors=self.surface.touching_neighbors,
        )


def _eval_tri_surface_curl(
    mesh: TriangularSurfaceMesh, tids: list[int] | range,
    uv: np.ndarray, w: np.ndarray, fe_order: Literal[1, 2],
) -> tuple[np.ndarray, np.ndarray]:
    _, dpu, dpv = _fe_triangle_basis_and_grad(uv, fe_order)
    nt, nq, nl = len(tids), int(uv.shape[0]), 3 if fe_order == 1 else 6
    xyz, curl = np.empty((nt, nq, 3)), np.empty((nt, nq, nl, 3))
    for i, ti in enumerate(tids):
        x, _, _, dxu, dxv = _eval_curved_tri_with_tangents(mesh, ti, uv)
        xyz[i] = x
        curl[i] = (
            dpu[:, :, None] * dxv[:, None, :] - dpv[:, :, None] * dxu[:, None, :]
        ) * w[:, None, None]
    return xyz, curl


def _eval_maue_pair_batch(
    pt: np.ndarray, ps: np.ndarray, xyz: np.ndarray, curl: np.ndarray,
    spec: MultigridKernelSpec, lib: Any | None, nt: int,
) -> np.ndarray:
    np_, nq, nl = int(pt.size), int(xyz.shape[1]), int(curl.shape[2])
    out = np.zeros((np_, nl, nl))
    if np_ == 0:
        return out
    if lib is not None:
        lib.mg_eval_maue_pairs_f64(
            np_, nl, nq, nq, _mg_arr_i64(pt), _mg_arr_i64(ps), _mg_arr_f64(xyz),
            _mg_arr_f64(curl), _mg_arr_f64(xyz), _mg_arr_f64(curl),
            _mg_arr_f64(out), int(nt),
        )
        return out
    for pi in range(np_):
        ti, tj = int(pt[pi]), int(ps[pi])
        out[pi] = np.einsum(
            "iad,ij,jbd->ab", curl[ti],
            eval_multigrid_sl_kernel(xyz[ti], xyz[tj], spec), curl[tj],
            optimize=True,
        )
    return out


class TriangularHypersingularBIEOperator:
    """Strictly SPD Maue--Galerkin 3D Laplace hypersingular operator :math:`N`."""

    _is_hypersingular_bie_operator: bool = True

    def __init__(
        self, mesh: TriangularSurfaceMesh, *, fe_order: Literal[1, 2] = 2,
        stab_alpha: float = 1.0, n_duffy_gl: int = 5, near_subdiv_gl: int = 4,
        near_distance_factor: float = 0.0,
        matvec_backend: MatvecBackendMode = "auto", fmm_tol: float = 1e-8,
        use_compiled_c: bool = True, n_threads: int = 0,
    ) -> None:
        if fe_order not in (1, 2):
            raise ValueError(f"fe_order must be 1 or 2, got {fe_order!r}")
        self.mesh, self.fe_order = mesh, fe_order
        self.stab_alpha, self.is_complex = float(stab_alpha), False
        self.dtype = np.dtype(np.float64)
        self.spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
        self.n_triangles, self.n_loc = mesh.n_triangles, 3 if fe_order == 1 else 6
        self.n_threads = int(n_threads)
        nv = int(mesh.vertices.shape[0])
        dc = [mesh.vertices[i].copy() for i in range(nv)]
        nrm_l = [np.zeros(3) for _ in range(nv)]
        edofs = np.empty((self.n_triangles, self.n_loc), dtype=np.int64)
        emap: dict[tuple[int, int], int] = {}
        rc = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        re = np.array([[0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])
        for ti in range(self.n_triangles):
            v0, v1, v2 = (int(v) for v in mesh.triangles[ti])
            edofs[ti, :3] = (v0, v1, v2)
            _, nc, _ = mesh.eval_curved_tri(ti, rc)
            for k, v in enumerate((v0, v1, v2)):
                nrm_l[v] += nc[k]
            if fe_order == 2:
                xe, ne, _ = mesh.eval_curved_tri(ti, re)
                for ek, (va, vb) in enumerate(((v0, v1), (v1, v2), (v2, v0))):
                    key = (va, vb) if va < vb else (vb, va)
                    mid = emap.get(key)
                    if mid is None:
                        mid = len(dc)
                        emap[key] = mid
                        dc.append(xe[ek].copy())
                        nrm_l.append(np.zeros(3))
                    nrm_l[mid] += ne[ek]
                    edofs[ti, 3 + ek] = mid
        self.elem_dofs, self.n_dofs = edofs, len(dc)
        self.dof_nodes, na = np.asarray(dc), np.asarray(nrm_l)
        self.dof_normals = na / np.maximum(
            np.linalg.norm(na, axis=1, keepdims=True), 1e-30,
        )

        quv, qw = _triangle_dunavant_rule(4)
        self.n_qt = int(quv.shape[0])
        self.n_quad = self.n_triangles * self.n_qt
        phiq, dpuq, dpvq = _fe_triangle_basis_and_grad(quv, fe_order)
        qxyz = np.empty((self.n_triangles, self.n_qt, 3))
        qcurl = np.empty((self.n_triangles, self.n_qt, self.n_loc, 3))
        mv = np.zeros(self.n_dofs)
        mr, mc, mvl, cr, cc = [], [], [], [], []
        cv: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]] = (
            [], [], [],
        )
        for ti in range(self.n_triangles):
            xq, _, jq, dxu, dxv = _eval_curved_tri_with_tangents(mesh, ti, quv)
            qxyz[ti] = xq
            dt_ = edofs[ti]
            cw = (
                dpuq[:, :, None] * dxv[:, None, :]
                - dpvq[:, :, None] * dxu[:, None, :]
            ) * qw[:, None, None]
            qcurl[ti], wq = cw, jq * qw
            mv[dt_] += phiq.T @ wq
            rr, cc_ = np.meshgrid(dt_, dt_, indexing="ij")
            mr.append(rr.ravel())
            mc.append(cc_.ravel())
            mvl.append((phiq.T @ (wq[:, None] * phiq)).ravel())
            rq, cq = np.meshgrid(
                np.arange(ti * self.n_qt, (ti + 1) * self.n_qt, dtype=np.int64),
                dt_, indexing="ij",
            )
            cr.append(rq.ravel())
            cc.append(cq.ravel())
            for a in range(3):
                cv[a].append(cw[:, :, a].ravel())
        self.quad_nodes, self.mass_vec = qxyz.reshape(self.n_quad, 3), mv
        self.mass_matrix = sps.coo_matrix(
            (np.concatenate(mvl), (np.concatenate(mr), np.concatenate(mc))),
            shape=(self.n_dofs, self.n_dofs),
        ).tocsr()
        n_c, c_lbl = sps.csgraph.connected_components(
            self.mass_matrix, directed=False,
        )
        self.n_components = int(n_c)
        self.component_labels = np.asarray(c_lbl, np.int64)
        self.stab_vecs = np.zeros((self.n_components, self.n_dofs))
        for cid in range(self.n_components):
            m = self.component_labels == cid
            self.stab_vecs[cid, m] = self.mass_vec[m]
        cra, cca = np.concatenate(cr), np.concatenate(cc)
        self.curl_mats: tuple[Any, Any, Any] = tuple(
            sps.coo_matrix(
                (np.concatenate(cv[a]), (cra, cca)),
                shape=(self.n_quad, self.n_dofs),
            ).tocsr()
            for a in range(3)
        )  # type: ignore[assignment]
        self._curl_csc = tuple(m.tocsc() for m in self.curl_mats)

        dself = [
            (ud, wd, *_fe_triangle_basis_and_grad(ud, fe_order)[1:])
            for a in range(self.n_qt)
            for ud, wd in [_triangle_duffy_self_nodes(
                float(quv[a, 0]), float(quv[a, 1]), n_duffy_gl,
            )]
        ]
        smaue = np.zeros((self.n_triangles, self.n_loc, self.n_loc))
        for ti in range(self.n_triangles):
            blk = np.zeros((self.n_loc, self.n_loc))
            for a, (ud, wd, du, dv) in enumerate(dself):
                xs, _, _, dxu, dxv = _eval_curved_tri_with_tangents(mesh, ti, ud)
                csd = (
                    du[:, :, None] * dxv[:, None, :]
                    - dv[:, :, None] * dxu[:, None, :]
                ) * wd[:, None, None]
                gr = eval_multigrid_sl_kernel(qxyz[ti, a : a + 1], xs, self.spec)[0]
                blk += qcurl[ti, a] @ np.tensordot(gr, csd, axes=([0], [0])).T
            smaue[ti] = 0.5 * (blk + blk.T)

        uvh, wh = _tri_tensor_gl_rule(near_subdiv_gl)
        hxyz, hcurl = _eval_tri_surface_curl(
            mesh, range(self.n_triangles), uvh, wh, fe_order,
        )
        adjs = [set(mesh.touching_neighbors[i]) for i in range(self.n_triangles)]
        ts = [set(s) for s in adjs]
        if near_distance_factor > 0.0 and self.n_triangles > 1:
            tv = mesh.vertices[mesh.triangles]
            ctrs = np.mean(tv, axis=1)
            rads = np.max(np.linalg.norm(tv - ctrs[:, None, :], axis=2), axis=1)
            cand = KDTree(ctrs).query_pairs(
                r=float(near_distance_factor) * 2.0 * float(np.max(rads)),
                output_type="ndarray",
            )
            if cand.size > 0:
                ci, cj = cand[:, 0], cand[:, 1]
                kp = np.linalg.norm(ctrs[ci] - ctrs[cj], axis=1) < float(
                    near_distance_factor
                ) * (rads[ci] + rads[cj])
                for tik, tjk in zip(ci[kp], cj[kp], strict=True):
                    adjs[int(tik)].add(int(tjk))
                    adjs[int(tjk)].add(int(tik))
        ptl, psl, cptl, cpsl = [], [], [], []
        for ti in range(self.n_triangles):
            for tj in sorted(adjs[ti]):
                (ptl if tj in ts[ti] else cptl).append(ti)
                (psl if tj in ts[ti] else cpsl).append(tj)
        lib = _get_mg_compiled_lib() if use_compiled_c else None
        cngl = max(int(near_subdiv_gl), 12)
        if cptl and cngl > near_subdiv_gl:
            uvc, wc = _tri_tensor_gl_rule(cngl)
            ctris = sorted(set(cptl) | set(cpsl))
            cm = {ti: i for i, ti in enumerate(ctris)}
            cxyz, ccurl = _eval_tri_surface_curl(mesh, ctris, uvc, wc, fe_order)
            clex = _eval_maue_pair_batch(
                np.asarray([cm[t] for t in cptl], np.int64),
                np.asarray([cm[t] for t in cpsl], np.int64),
                cxyz, ccurl, self.spec, lib, self.n_threads,
            )
            clsm = _eval_maue_pair_batch(
                np.asarray(cptl, np.int64), np.asarray(cpsl, np.int64),
                qxyz, qcurl, self.spec, lib, self.n_threads,
            )
        else:
            ptl.extend(cptl)
            psl.extend(cpsl)
            cptl, cpsl = [], []
            clex = clsm = np.zeros((0, self.n_loc, self.n_loc))
        pta, psa = np.asarray(ptl, np.int64), np.asarray(psl, np.int64)
        sids = np.arange(self.n_triangles, dtype=np.int64)
        nex_b = _eval_maue_pair_batch(
            pta, psa, hxyz, hcurl, self.spec, lib, self.n_threads,
        )
        nsm_b = _eval_maue_pair_batch(
            pta, psa, qxyz, qcurl, self.spec, lib, self.n_threads,
        )
        ssm_b = _eval_maue_pair_batch(
            sids, sids, qxyz, qcurl, self.spec, lib, self.n_threads,
        )
        dr, dc_, dv, ev = [], [], [], []
        for ti, tj, eb, sb in (
            *((t, t, smaue[t], ssm_b[t]) for t in range(self.n_triangles)),
            *((ptl[p], psl[p], nex_b[p], nsm_b[p]) for p in range(len(ptl))),
            *((cptl[p], cpsl[p], clex[p], clsm[p]) for p in range(len(cptl))),
        ):
            rr, cc_ = np.meshgrid(edofs[ti], edofs[tj], indexing="ij")
            dr.append(rr.ravel())
            dc_.append(cc_.ravel())
            dv.append((eb - sb).ravel())
            ev.append(eb.ravel())
        rcat, ccat = np.concatenate(dr), np.concatenate(dc_)
        dcsr = sps.coo_matrix(
            (np.concatenate(dv), (rcat, ccat)), shape=(self.n_dofs, self.n_dofs),
        ).tocsr()
        self.delta_near_csr: sps.csr_matrix = (0.5 * (dcsr + dcsr.T)).tocsr()
        nex = sps.coo_matrix(
            (np.concatenate(ev), (rcat, ccat)), shape=(self.n_dofs, self.n_dofs),
        ).tocsr()
        if self.stab_alpha != 0.0:
            nex = (nex + sps.diags(
                self.stab_alpha * np.sum(self.stab_vecs * self.stab_vecs, axis=0),
                format="csr",
            )).tocsr()
        self.near_exact_csr: sps.csr_matrix = (0.5 * (nex + nex.T)).tocsr()
        self._fmm: AdaptiveNativeFMM | None = None
        self._dense_mat: np.ndarray | None = None
        if matvec_backend == "fmm" or (
            matvec_backend == "auto" and self.n_dofs > 1024
        ):
            self._fmm = AdaptiveNativeFMM(
                self.quad_nodes, kernel="laplace", tol=float(fmm_tol),
                normalization="green", layout="Nxd",
            )
        else:
            ga = eval_multigrid_sl_kernel(
                self.quad_nodes, self.quad_nodes, self.spec,
            )
            mat = self.delta_near_csr.toarray()
            for a in range(3):
                ca = self.curl_mats[a].toarray()
                mat += ca.T @ ga @ ca
            if self.stab_alpha != 0.0:
                mat += self.stab_alpha * (self.stab_vecs.T @ self.stab_vecs)
            self._dense_mat = 0.5 * (mat + mat.T)

    def matvec(self, u: np.ndarray) -> np.ndarray:
        """Apply the strictly SPD stabilized hypersingular operator :math:`N u`."""
        vec = as_f64(u).reshape(self.n_dofs)
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        assert self._fmm is not None
        p3 = self._fmm.evaluate(
            charges=np.vstack([self.curl_mats[a] @ vec for a in range(3)]), pg=1,
        ).pot
        out = sum(self.curl_mats[a].T @ p3[a] for a in range(3)) + (
            self.delta_near_csr @ vec
        )
        if self.stab_alpha != 0.0:
            out = out + self.stab_vecs.T @ (self.stab_alpha * (self.stab_vecs @ vec))
        return np.asarray(out, dtype=np.float64)

    def rhs_from_nodal_function(self, f_nodal: np.ndarray) -> np.ndarray:
        """Return Galerkin load vector ``M_gal @ f_nodal`` for nodal data."""
        return np.asarray(
            self.mass_matrix @ as_f64(f_nodal).reshape(self.n_dofs), np.float64,
        )

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None,
    ) -> OctreeBIEMultigrid:
        """Build an :class:`OctreeBIEMultigrid` preconditioner for :math:`N`."""
        return build_hypersingular_multigrid(self, config)
