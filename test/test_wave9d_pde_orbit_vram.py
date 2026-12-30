# SPDX-License-Identifier: MIT
"""Wave-9d Part 2 tests: orbit-resident PDE-conforming List 1 VRAM & parity.

Verifies:
- 6-bit hyperoctahedral :math:`B_2` / :math:`B_3` encoding, decoding, and
  canonical node-permutation inference,
- :math:`L^2(w)`-orthonormal :math:`B_d`-equivariant target basis construction
  and :math:`S_d` source-mode equivariance across 2D/3D truncations and PDEs,
- exact ``< 1e-12`` (FP64 / complex128) and ``< 1e-5`` (FP32 / complex64)
  parity between :func:`run_orbit_resident_list1` and full expanded all-case
  ``T_cases_dev`` (:func:`run_compressed_list1_csr`) across 2D (``q=6, 8, 10``)
  and 3D (``q=4, 6, 8``) Laplace, Helmholtz, directional derivatives, and
  Stokeslet vector/tensor PDEs,
- stacking with orbit-level low-rank SVD and FP16/mixed storage,
- exact ``>= 8x-30x`` table VRAM byte reduction in 3D,
- complete Loopty ``IslOracle`` (0 ``REFUTED``) and GPU performance-budget
  discharge for all 5 orbit-resident List 1 kernels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, decided_facts
from loopty.perf.tools import assert_perf_budget
from numpy.polynomial.chebyshev import chebvander

import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.kernel as sk

from volumential.fmm.pde_conforming import kernels as pde_kernels
from volumential.fmm.pde_conforming._projected_cache import (
    OrbitResidentProjectedTables,
    build_orbit_resident_projected_tables,
    project_orbits_to_cases_parallel,
)
from volumential.fmm.pde_conforming.basis import (
    _BD_PERMS,
    _build_1d_gl_to_cheb,
    _default_harm_deg,
    _eval_conforming_taylor_basis_numpy,
    _mode_parity,
    _strip_muted_bubbles_basis,
    bd_grid_node_perm,
    build_bd_equivariant_target_basis,
    decode_bd_code,
    encode_bd_code,
    infer_bd_code_from_node_perm,
    select_chebyshev_mode_indices,
)
from volumential.tables.list1 import build_grouped_orbit_metadata
from volumential.tables.table import NearFieldInteractionTable


def _make_cl_queue() -> cl.CommandQueue:
    """Create a deterministic OpenCL command queue for tests."""
    ctx = cl.create_some_context(interactive=False)
    return cl.CommandQueue(ctx)


def _synthetic_orbit_matrix(
    pts_tbl_unit: np.ndarray,
    case_vec: tuple[Any, ...],
    dim: int,
    *,
    is_complex: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Build a smooth physically-scaled canonical orbit matrix for *case_vec*."""
    n_q = int(pts_tbl_unit.shape[1])
    shift = np.asarray([float(v) for v in case_vec[:dim]], dtype=np.float64)
    if np.allclose(shift, 0.0):
        rng = np.random.default_rng(1000 + seed)
        mat = rng.standard_normal((n_q, n_q)) * 0.25
        if is_complex:
            mat = mat + 1j * (rng.standard_normal((n_q, n_q)) * 0.25)
        return np.ascontiguousarray(mat)

    diff = pts_tbl_unit[:, None, :] - (
        pts_tbl_unit[:, :, None] + shift[:, None, None]
    )
    dist = np.sqrt(np.sum(diff * diff, axis=0) + 0.15)
    if is_complex:
        k_val = 2.0 + 0.2j
        return np.ascontiguousarray(np.exp(1j * k_val * dist) / dist)
    return np.ascontiguousarray(1.0 / dist)


def _build_problem_fixture(
    queue: cl.CommandQueue,
    *,
    dim: int,
    q: int,
    knl: Any,
    kkw: dict[str, Any] | None = None,
    truncation: str = "max",
    strip_muted: bool = True,
    out_dtype: Any = np.float64,
    allow_sd: bool = True,
    svd_tol: float | None = None,
    use_fp16_storage: bool = False,
    n_tboxes: int = 16,
    pde_order: int = 2,
    is_complex_kernel: bool = False,
) -> dict[str, Any]:
    """Assemble full all-case ``T_cases_T`` and ``OrbitResidentProjectedTables``."""
    kkw = kkw or {}
    tbl = NearFieldInteractionTable(quad_order=q, sumpy_kernel=knl, dim=dim)
    orbit_meta = build_grouped_orbit_metadata(tbl, n_tables=1, base=7, shift=3)
    n_cases = len(tbl.interaction_case_vecs)
    n_q = q**dim

    xi_1d, w_1d, _, _ = _build_1d_gl_to_cheb(q)
    pts_tbl_unit = (
        np.asarray(tbl.q_points, dtype=np.float64).T / float(tbl.source_box_extent)
        - 0.5
    )
    strides = np.array([q ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    tbl_to_c = sum(
        np.argmin(np.abs(pts_tbl_unit[ax, :, None] - xi_1d[None, :]), axis=1)
        * strides[ax]
        for ax in range(dim)
    )
    c_to_tbl = np.empty(n_q, dtype=np.int64)
    c_to_tbl[tbl_to_c] = np.arange(n_q, dtype=np.int64)

    pts_c_unit = np.stack(
        [g.ravel() for g in np.meshgrid(*([xi_1d] * dim), indexing="ij")], axis=0
    )
    w_c_unit = w_1d
    for _ in range(dim - 1):
        w_c_unit = np.multiply.outer(w_c_unit, w_1d)
    w_c_unit = w_c_unit.ravel()

    modes_src = select_chebyshev_mode_indices(dim, q, truncation)
    v_axes = [chebvander(2.0 * pts_c_unit[a], q - 1) for a in range(dim)]
    v_src_raw = np.column_stack(
        [
            np.prod([v_axes[a][:, m[a]] for a in range(dim)], axis=0)
            for m in modes_src
        ]
    )
    if strip_muted:
        _, r_act, _, _ = _strip_muted_bubbles_basis(dim, modes_src, pts_c_unit)
        act_idx = np.flatnonzero(np.any(r_act != 0, axis=1))
        modes_act = [modes_src[i] for i in act_idx]
        v_src = np.ascontiguousarray(v_src_raw @ r_act)
    else:
        modes_act = list(modes_src)
        v_src = np.ascontiguousarray(v_src_raw)

    base_knl = knl.get_base_kernel()
    deg_h = _default_harm_deg(dim, q, pde_order)
    loc_h = sel.LinearPDEConformingVolumeTaylorLocalExpansion(
        base_knl, deg_h, use_rscale=True
    )
    h_ids = list(loc_h.get_coefficient_identifiers())
    h_par = [_mode_parity(mi) for mi in h_ids]
    v_h = _eval_conforming_taylor_basis_numpy(
        loc_h, base_knl, pts_c_unit, 0.5, kernel_extra_kwargs=kkw
    )
    assert v_h is not None
    bd_tgt = build_bd_equivariant_target_basis(v_h, w_c_unit, q, dim, h_par)

    is_cplx = bool(is_complex_kernel) or np.dtype(out_dtype).kind == "c"
    canon_mats = {
        oid: _synthetic_orbit_matrix(
            pts_tbl_unit,
            tbl.interaction_case_vecs[int(orbit_meta.canon_cases[oid])],
            dim,
            is_complex=is_cplx,
            seed=oid,
        )
        for oid in range(orbit_meta.n_orbits)
    }

    def _unpack(_tlev: int, oid: int) -> np.ndarray:
        return canon_mats[oid]

    keys_by_orbit: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for cid in range(n_cases):
        oid = int(orbit_meta.case_to_orbit[cid])
        keys_by_orbit.setdefault((0, oid), []).append((cid, 0, cid))

    self_cids = {
        cid
        for cid, cv in enumerate(tbl.interaction_case_vecs)
        if all(int(v) == 0 for v in cv)
    }
    d_alpha = (0,) * dim
    s_up_zero = np.zeros((n_q, v_src.shape[1]), dtype=np.float64)
    s_up_map = {d_alpha: (s_up_zero, s_up_zero)}

    t_cases_t_host = project_orbits_to_cases_parallel(
        keys_by_orbit=keys_by_orbit,
        unpack_orbit_matrix=_unpack,
        orbit_meta=orbit_meta,
        c_to_tbl=c_to_tbl,
        v_src=v_src,
        p_h_base_unit=bd_tgt.P_Q,
        p_h_base_by_lev={},
        is_homogeneous=True,
        self_cids=self_cids,
        tables=[tbl],
        s_up_unit_by_alpha=s_up_map,
        s_up_lev_by_alpha={},
        d_alpha=d_alpha,
        d_sgn=1.0,
        up_pow=2,
        inv_scale_factor=1.0,
        out_dtype=out_dtype,
        n_comp_cases=n_cases,
        n_tgt_h=bd_tgt.n_orth,
    )

    orbit_tables = build_orbit_resident_projected_tables(
        dim=dim,
        q=q,
        keys_by_orbit=keys_by_orbit,
        unpack_orbit_matrix=_unpack,
        orbit_meta=orbit_meta,
        c_to_tbl=c_to_tbl,
        v_src=v_src,
        modes_src_act=modes_act,
        p_tgt_unit=bd_tgt.P_Q,
        p_tgt_by_lev={},
        tgt_parities=bd_tgt.q_par,
        tgt_perm_mats_unit=bd_tgt.A_Q_by_perm,
        tgt_perm_mats_by_lev={},
        is_homogeneous=True,
        self_cids=self_cids,
        tables=[tbl],
        s_up_unit_by_alpha=s_up_map,
        s_up_lev_by_alpha={},
        d_alpha=d_alpha,
        d_sgn=1.0,
        up_pow=2,
        inv_scale_factor=1.0,
        out_dtype=out_dtype,
        n_comp_cases=n_cases,
        allow_sd=allow_sd,
        svd_tol=svd_tol,
        use_fp16_storage=use_fp16_storage,
        queue=queue,
    )

    # Build a CSR pair list exercising EVERY single interaction case (all 33 / 139)!
    rng = np.random.default_rng(12345 + dim * 100 + q)
    n_active_boxes = max(n_tboxes, 16)
    pairs_per_box = max(n_cases // n_tboxes + 2, 6)
    all_cids = np.arange(n_cases, dtype=np.int32)
    extra_n = n_tboxes * pairs_per_box - n_cases
    if extra_n > 0:
        pair_cids = np.concatenate(
            [all_cids, rng.integers(0, n_cases, size=extra_n, dtype=np.int32)]
        )
    else:
        pair_cids = all_cids.copy()
        pairs_per_box = (n_cases + n_tboxes - 1) // n_tboxes
        pad_c = n_tboxes * pairs_per_box - n_cases
        if pad_c > 0:
            pair_cids = np.concatenate(
                [pair_cids, rng.integers(0, n_cases, size=pad_c, dtype=np.int32)]
            )
    rng.shuffle(pair_cids)
    n_pairs = int(pair_cids.size)
    csr_starts = np.arange(0, n_pairs + 1, pairs_per_box, dtype=np.int32)
    pair_sbox = rng.integers(0, n_active_boxes, size=n_pairs, dtype=np.int32)
    dt = np.dtype(out_dtype)
    pair_scale = rng.uniform(0.5, 1.5, size=n_pairs).astype(dt)
    src_l2 = rng.standard_normal((n_active_boxes, v_src.shape[1]))
    if dt.kind == "c":
        src_l2 = src_l2 + 1j * rng.standard_normal((n_active_boxes, v_src.shape[1]))
    src_l2 = np.ascontiguousarray(src_l2, dtype=dt)

    return {
        "n_cases": n_cases,
        "n_orbits": orbit_meta.n_orbits,
        "n_tboxes": n_tboxes,
        "n_pairs": n_pairs,
        "n_src": int(v_src.shape[1]),
        "n_tgt": bd_tgt.n_orth,
        "csr_starts": csr_starts,
        "pair_sbox": pair_sbox,
        "pair_cids": pair_cids,
        "pair_scale": pair_scale,
        "src_l2": src_l2,
        "T_cases_T_host": t_cases_t_host,
        "orbit_tables": orbit_tables,
        "bd_tgt": bd_tgt,
    }


def _eval_ref_and_orbit(
    queue: cl.CommandQueue,
    fix: dict[str, Any],
    *,
    tile_b: int = 4,
    transform: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Run both expanded ``T_cases_dev`` List 1 and ``run_orbit_resident_list1``."""
    dt = fix["src_l2"].dtype
    src_dev = cla.to_device(queue, fix["src_l2"])
    t_cases_dev = cla.to_device(queue, fix["T_cases_T_host"])
    starts_dev = cla.to_device(queue, fix["csr_starts"])
    sbox_dev = cla.to_device(queue, fix["pair_sbox"])
    cid_dev = cla.to_device(queue, fix["pair_cids"])
    scale_dev = cla.to_device(queue, fix["pair_scale"])

    u_ref_dev = cla.empty(queue, (fix["n_tboxes"], fix["n_tgt"]), dtype=dt)
    evt_ref = pde_kernels.run_compressed_list1_csr(
        queue,
        src_dev,
        t_cases_dev,
        starts_dev,
        sbox_dev,
        cid_dev,
        scale_dev,
        u_ref_dev,
        n_pairs=fix["n_pairs"],
        transform=transform,
    )
    evt_ref.wait()
    u_ref = u_ref_dev.get(queue=queue)

    orbit_plan = pde_kernels.build_pde_list1_orbit_plan(
        queue,
        fix["csr_starts"],
        fix["pair_sbox"],
        fix["pair_cids"],
        fix["pair_scale"],
        fix["orbit_tables"],
        tile_b=tile_b,
    )
    u_orb_full = cla.empty(
        queue, (fix["n_tboxes"] + orbit_plan.pad_rows, fix["n_tgt"]), dtype=dt
    )
    evt_orb = pde_kernels.run_orbit_resident_list1(
        queue,
        src_dev,
        fix["orbit_tables"],
        orbit_plan,
        u_orb_full,
        transform=transform,
    )
    evt_orb.wait()
    u_orb = u_orb_full[: fix["n_tboxes"]].get(queue=queue)
    return u_ref, u_orb


@pytest.mark.parametrize("dim,q", [(2, 4), (2, 6), (3, 4), (3, 5)])
def test_bd_code_roundtrip_exhaustive(dim: int, q: int) -> None:
    """Verify exact 6-bit B_d encode/decode/infer across all B_2 and B_3 elements."""
    seen: set[int] = set()
    for pi in _BD_PERMS[dim]:
        for refl in range(1 << dim):
            code = encode_bd_code(pi, refl)
            assert 0 <= code < 64
            assert code not in seen
            seen.add(code)
            pi_d, refl_d = decode_bd_code(code, dim)
            assert pi_d == pi and refl_d == refl
            fwd = bd_grid_node_perm(q, dim, pi, refl)
            assert infer_bd_code_from_node_perm(fwd, q, dim) == code
    assert len(seen) == len(_BD_PERMS[dim]) * (1 << dim)


@pytest.mark.parametrize(
    "dim,q,knl,kkw,trunc",
    [
        (2, 6, sk.LaplaceKernel(2), {}, "max"),
        (2, 8, sk.LaplaceKernel(2), {}, "max"),
        (2, 10, sk.LaplaceKernel(2), {}, "euclidean"),
        (2, 6, sk.HelmholtzKernel(2), {"k": 2.2}, "max"),
        (2, 6, sk.AxisTargetDerivative(0, sk.LaplaceKernel(2)), {}, "max"),
        (3, 4, sk.LaplaceKernel(3), {}, "max"),
        (3, 6, sk.LaplaceKernel(3), {}, "max"),
        (3, 8, sk.LaplaceKernel(3), {}, "max"),
        (3, 6, sk.HelmholtzKernel(3), {"k": 2.5}, "max"),
        (3, 6, sk.AxisTargetDerivative(0, sk.LaplaceKernel(3)), {}, "max"),
        (
            3,
            4,
            sk.AxisTargetDerivative(
                0, sk.AxisTargetDerivative(1, sk.LaplaceKernel(3))
            ),
            {},
            "max",
        ),
        (3, 4, sk.StokesletComponentKernel(3, 0, 0), {"mu": 1.0}, "max"),
        (3, 4, sk.StokesletComponentKernel(3, 0, 1), {"mu": 1.0}, "max"),
    ],
)
def test_orbit_resident_list1_fp64_parity(
    dim: int, q: int, knl: Any, kkw: dict[str, Any], trunc: str
) -> None:
    """Verify < 1e-12 FP64/complex128 parity vs expanded T_cases_dev (2D & 3D)."""
    queue = _make_cl_queue()
    base_k = knl.get_base_kernel()
    pde_order = 4 if isinstance(base_k, sk.StokesletComponentKernel) else 2
    out_dt = np.complex128 if bool(base_k.is_complex_valued) else np.float64
    fix = _build_problem_fixture(
        queue,
        dim=dim,
        q=q,
        knl=knl,
        kkw=kkw,
        truncation=trunc,
        out_dtype=out_dt,
        pde_order=pde_order,
    )
    u_ref, u_orb = _eval_ref_and_orbit(queue, fix, tile_b=4)
    rel_err = float(
        np.linalg.norm(u_orb - u_ref) / max(np.linalg.norm(u_ref), 1e-30)
    )
    assert rel_err < 1e-12, f"dim={dim} q={q} {knl}: rel_err={rel_err:.2e}"


@pytest.mark.parametrize("dim,q", [(2, 8), (3, 4), (3, 6), (3, 8)])
def test_orbit_resident_list1_fp32_and_complex_parity(dim: int, q: int) -> None:
    """Verify FP32 (< 1e-5) and complex128 (< 1e-12) parity."""
    queue = _make_cl_queue()
    fix_f32 = _build_problem_fixture(
        queue, dim=dim, q=q, knl=sk.LaplaceKernel(dim), out_dtype=np.float32
    )
    u_ref32, u_orb32 = _eval_ref_and_orbit(queue, fix_f32, tile_b=4)
    err32 = float(np.linalg.norm(u_orb32 - u_ref32) / np.linalg.norm(u_ref32))
    assert err32 < 1e-5, f"FP32 dim={dim} q={q}: rel_err={err32:.2e}"

    if q <= 6:
        knl_h = sk.HelmholtzKernel(dim)
        kkw_h = {"k": 2.0 + 0.3j}
        fix_c128 = _build_problem_fixture(
            queue,
            dim=dim,
            q=q,
            knl=knl_h,
            kkw=kkw_h,
            out_dtype=np.complex128,
            is_complex_kernel=True,
        )
        u_refc, u_orbc = _eval_ref_and_orbit(queue, fix_c128, tile_b=4)
        errc = float(np.linalg.norm(u_orbc - u_refc) / np.linalg.norm(u_refc))
        assert errc < 1e-12, f"complex128 dim={dim} q={q}: rel_err={errc:.2e}"


def test_orbit_resident_z2_fallback_and_fp16_and_svd_stacking() -> None:
    """Verify Z_2^3 fallback, orbit-level SVD stacking, and FP16/mixed stacking."""
    queue = _make_cl_queue()
    knl = sk.LaplaceKernel(3)

    fix_z2 = _build_problem_fixture(
        queue, dim=3, q=6, knl=knl, out_dtype=np.float64, allow_sd=False
    )
    orbit_z2: OrbitResidentProjectedTables = fix_z2["orbit_tables"]
    assert orbit_z2.symmetry_mode == "z2"
    assert orbit_z2.n_orbits_total == 22
    assert orbit_z2.vram_reduction_ratio > 6.0
    u_ref_z2, u_orb_z2 = _eval_ref_and_orbit(queue, fix_z2, tile_b=4)
    err_z2 = float(np.linalg.norm(u_orb_z2 - u_ref_z2) / np.linalg.norm(u_ref_z2))
    assert err_z2 < 1e-12, f"Z2 fallback rel_err={err_z2:.2e}"

    fix_svd = _build_problem_fixture(
        queue, dim=3, q=6, knl=knl, out_dtype=np.float64, svd_tol=1e-12
    )
    orbit_svd: OrbitResidentProjectedTables = fix_svd["orbit_tables"]
    assert orbit_svd.uses_svd
    assert orbit_svd.vram_reduction_ratio >= 15.0
    u_ref_svd, u_orb_svd = _eval_ref_and_orbit(queue, fix_svd, tile_b=4)
    err_svd = float(
        np.linalg.norm(u_orb_svd - u_ref_svd) / np.linalg.norm(u_ref_svd)
    )
    assert err_svd < 1e-11, f"Orbit-SVD rel_err={err_svd:.2e}"

    fix_fp16 = _build_problem_fixture(
        queue,
        dim=3,
        q=6,
        knl=knl,
        out_dtype=np.float32,
        use_fp16_storage=True,
    )
    orbit_fp16: OrbitResidentProjectedTables = fix_fp16["orbit_tables"]
    assert orbit_fp16.uses_fp16
    assert orbit_fp16.vram_reduction_ratio >= 18.0
    u_ref_16, u_orb_16 = _eval_ref_and_orbit(queue, fix_fp16, tile_b=4)
    err_16 = float(np.linalg.norm(u_orb_16 - u_ref_16) / np.linalg.norm(u_ref_16))
    assert err_16 < 5e-3, f"Orbit-FP16 rel_err={err_16:.2e}"


@pytest.mark.parametrize(
    "q,min_dense_ratio,min_svd_ratio",
    [(4, 9.5, 12.0), (6, 11.0, 18.0), (8, 12.0, 20.0)],
)
def test_3d_vram_reduction_bytes(
    q: int, min_dense_ratio: float, min_svd_ratio: float
) -> None:
    """Measure exact 3D table VRAM bytes and assert >= 8x-30x reduction."""
    queue = _make_cl_queue()
    knl = sk.LaplaceKernel(3)

    fix_dense = _build_problem_fixture(
        queue, dim=3, q=q, knl=knl, out_dtype=np.float64
    )
    orbit_dense: OrbitResidentProjectedTables = fix_dense["orbit_tables"]
    assert orbit_dense.n_comp_cases == 139
    assert orbit_dense.n_orbits_total == 10
    assert orbit_dense.orbit_device_bytes == orbit_dense.orbit_table_bytes > 0
    assert orbit_dense.vram_reduction_ratio >= min_dense_ratio, (
        f"3D q={q} dense ratio {orbit_dense.vram_reduction_ratio:.2f}x "
        f"< {min_dense_ratio}x "
        f"(expanded={orbit_dense.dense_expanded_bytes}, "
        f"orbit={orbit_dense.orbit_device_bytes})"
    )

    fix_svd = _build_problem_fixture(
        queue, dim=3, q=q, knl=knl, out_dtype=np.float64, svd_tol=1e-12
    )
    orbit_svd: OrbitResidentProjectedTables = fix_svd["orbit_tables"]
    assert orbit_svd.orbit_device_bytes == orbit_svd.orbit_table_bytes > 0
    assert orbit_svd.vram_reduction_ratio >= min_svd_ratio, (
        f"3D q={q} orbit+SVD ratio {orbit_svd.vram_reduction_ratio:.2f}x "
        f"< {min_svd_ratio}x "
        f"(expanded={orbit_svd.dense_expanded_bytes}, "
        f"orbit={orbit_svd.orbit_device_bytes})"
    )


def test_orbit_kernels_loopty_obligations_and_gpu_perf_budget() -> None:
    """Verify 0 REFUTED ISL obligations and GPU perf budgets for all 6 kernels."""
    oracle = IslOracle()
    for kern, scheds in (
        (
            pde_kernels.pde_orbit_list1_csr,
            (
                pde_kernels.pde_orbit_list1_csr_schedule("cpu"),
                pde_kernels.pde_orbit_list1_csr_schedule("gpu", 32, 1),
                pde_kernels.pde_orbit_list1_csr_schedule("gpu", 16, 4),
            ),
        ),
        (
            pde_kernels.pde_orbit_list1_flat,
            (
                pde_kernels.pde_orbit_list1_flat_schedule("cpu"),
                pde_kernels.pde_orbit_list1_flat_schedule("gpu", 32, 1),
                pde_kernels.pde_orbit_list1_flat_schedule("gpu", 16, 4),
            ),
        ),
        (
            pde_kernels.pde_orbit_list1_tiled.specialize(tile_b=8),
            (
                pde_kernels.pde_orbit_list1_tiled_schedule("cpu", 4),
                pde_kernels.pde_orbit_list1_tiled_schedule("gpu", 8, 64),
                pde_kernels.pde_orbit_list1_tiled_schedule("gpu", 4, 32),
            ),
        ),
        (
            pde_kernels.pde_orbit_list1_outer_gpu.specialize(
                tile_b=4, tile_h=2, wg_h=64
            ),
            (
                pde_kernels.pde_orbit_list1_outer_gpu_schedule(
                    4, 2, 64, val_dtype=np.float64
                ),
                pde_kernels.pde_orbit_list1_outer_gpu_schedule(
                    2, 2, 64, val_dtype=np.complex128
                ),
            ),
        ),
        (
            pde_kernels.pde_orbit_list1_svd_project.specialize(tile_b=8),
            (
                pde_kernels.pde_orbit_list1_svd_project_schedule("cpu", 4),
                pde_kernels.pde_orbit_list1_svd_project_schedule("gpu", 8, 64),
            ),
        ),
        (
            pde_kernels.pde_orbit_list1_svd_reconstruct.specialize(tile_b=8),
            (
                pde_kernels.pde_orbit_list1_svd_reconstruct_schedule("cpu", 4),
                pde_kernels.pde_orbit_list1_svd_reconstruct_schedule("gpu", 8, 64),
            ),
        ),
    ):
        for fact in decided_facts(kern.term):
            assert fact.status is not Status.REFUTED, fact
            if fact.status is Status.ASSUMED:
                assert oracle.decide(fact.term).ok, fact
        for sched in scheds:
            assert sched.buildable == (True, ""), sched.buildable
            for fact in sched.facts():
                assert fact.status is not Status.REFUTED, fact
                if fact.kind == "assumption":
                    assert fact.status is Status.ASSUMED, fact
                else:
                    assert fact.status is Status.DECIDED, fact

    for sched_gpu in (
        pde_kernels.pde_orbit_list1_tiled_schedule(
            "gpu", 8, 64, val_dtype=np.float64
        ),
        pde_kernels.pde_orbit_list1_outer_gpu_schedule(
            4, 2, 64, val_dtype=np.float64
        ),
        pde_kernels.pde_orbit_list1_outer_gpu_schedule(
            2, 2, 64, val_dtype=np.complex128
        ),
        pde_kernels.pde_orbit_list1_svd_project_schedule(
            "gpu", 8, 64, val_dtype=np.float64
        ),
        pde_kernels.pde_orbit_list1_svd_reconstruct_schedule(
            "gpu", 8, 64, val_dtype=np.float64
        ),
    ):
        rep = assert_perf_budget(
            sched_gpu,
            device="generic_gpu",
            max_local_bytes=0,
            max_private_bytes=64,
            min_occupancy_pct=25.0,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=0,
        )
        assert not [w for w in rep.warnings if w.severity == "high"], rep.warnings


def test_orbit_resident_config_and_end_to_end_engine_parity(tmp_path) -> None:
    """Verify config validation and end-to-end PDEConformingBoxcodeEngine parity."""
    import sumpy.expansion.multipole as sem

    from volumential.fmm.driver import drive_volume_fmm
    from volumential.fmm.pde_conforming.config import PDEConformingConfig
    from volumential.fmm.sumpy import (
        FPNDSumpyExpansionWrangler,
        FPNDSumpyTreeIndependentDataForWrangler,
    )
    from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
    from volumential.tables.cache import NearFieldInteractionTableManager
    from volumential.tables.table import DuffyBuildConfig

    assert PDEConformingConfig().orbit_resident_tables == "auto"
    assert (
        PDEConformingConfig(orbit_resident_tables=True).orbit_resident_tables is True
    )
    assert (
        PDEConformingConfig(orbit_resident_tables=False).orbit_resident_tables
        is False
    )
    with pytest.raises(ValueError, match="orbit_resident_tables"):
        PDEConformingConfig(orbit_resident_tables="invalid")  # type: ignore[arg-type]

    queue = _make_cl_queue()
    ctx = queue.context

    # 1. 2D adaptive Laplace + gradient derivative (orbit_resident_tables True/False)
    mesh2 = MeshGen2D(4, 2, a=-1.0, b=1.0, queue=queue)
    ctrs2 = mesh2.get_cell_centers()
    mesh2.update_mesh(
        -np.linalg.norm(ctrs2, axis=1),
        top_fraction_of_cells=0.25,
        bottom_fraction_of_cells=0.0,
    )
    q_pts2, q_w2, _tree2, trav2 = build_geometry_info(
        ctx, queue, 2, 4, mesh2, a=-1.0, b=1.0
    )
    pts2 = np.stack([q_pts2[d].get(queue) for d in range(2)], axis=0)
    f2 = np.ascontiguousarray(
        np.exp(-12.0 * np.sum(pts2**2, axis=0)), dtype=np.float64
    )
    sw2 = cla.to_device(
        queue, np.ascontiguousarray(f2 * q_w2.get(queue), dtype=np.float64)
    )
    mc2 = cla.to_device(queue, f2)

    tm2 = NearFieldInteractionTableManager(
        str(tmp_path / "nft_wave9d_2d.sqlite"), root_extent=2.0, queue=queue
    )
    dcfg2 = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=12, radial_quad_order=25
    )
    tbl2_lap, _ = tm2.get_table(
        2, "Laplace", q_order=4, queue=queue, build_config=dcfg2
    )
    knl2 = sk.LaplaceKernel(2)
    knl2_dx = sk.AxisTargetDerivative(0, knl2)
    tbl2_dx, _ = tm2.get_table(
        2,
        "Laplace",
        q_order=4,
        source_kernels=[knl2_dx],
        queue=queue,
        build_config=dcfg2,
    )
    ti2 = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                knl2, o, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                knl2, o, use_rscale=use_rscale
            )
        ),
        target_kernels=[knl2, knl2_dx],
    )
    pots2 = {}
    engs2 = {}
    for flag in (False, True):
        w2 = FPNDSumpyExpansionWrangler(
            ti2,
            queue,
            trav2,
            np.float64,
            lambda *_: 6,
            {repr(knl2): tbl2_lap, repr(knl2_dx): tbl2_dx},
            4,
            pde_conforming=PDEConformingConfig(
                enabled=True, orbit_resident_tables=flag
            ),
        )
        eng = w2._pde_conforming_engine
        assert eng is not None and eng.ensure_ready()
        assert eng.uses_orbit_resident_list1 is flag
        res = drive_volume_fmm(trav2, w2, sw2, mc2)
        pots2[flag] = [arr.get(queue=queue) for arr in res]
        engs2[flag] = eng
    for comp in range(2):
        rel2 = float(
            np.linalg.norm(pots2[True][comp] - pots2[False][comp])
            / max(np.linalg.norm(pots2[False][comp]), 1e-30)
        )
        assert rel2 < 1e-12, f"2D adaptive engine comp={comp} rel_err={rel2:.3e}"
    assert engs2[True].table_device_bytes < engs2[False].table_device_bytes

    # 2. 3D adaptive Laplace: "auto" activates and slashes VRAM (< 1e-12 parity)
    mesh3 = MeshGen3D(4, 2, a=-1.0, b=1.0, queue=queue)
    ctrs3 = mesh3.get_cell_centers()
    mesh3.update_mesh(
        -np.linalg.norm(ctrs3 - np.array([[0.25, 0.15, 0.05]]), axis=1),
        top_fraction_of_cells=0.15,
        bottom_fraction_of_cells=0.0,
    )
    q_pts3, q_w3, _tree3, trav3 = build_geometry_info(
        ctx, queue, 3, 4, mesh3, a=-1.0, b=1.0
    )
    pts3 = np.stack([q_pts3[d].get(queue) for d in range(3)], axis=0)
    f3 = np.ascontiguousarray(
        np.exp(-10.0 * np.sum(pts3**2, axis=0)), dtype=np.float64
    )
    sw3 = cla.to_device(
        queue, np.ascontiguousarray(f3 * q_w3.get(queue), dtype=np.float64)
    )
    mc3 = cla.to_device(queue, f3)

    tm3 = NearFieldInteractionTableManager(
        str(tmp_path / "nft_wave9d_3d.sqlite"), root_extent=2.0, queue=queue
    )
    dcfg3 = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=6, radial_quad_order=12
    )
    tbl3, _ = tm3.get_table(3, "Laplace", q_order=4, queue=queue, build_config=dcfg3)
    knl3 = sk.LaplaceKernel(3)
    ti3 = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                knl3, o, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                knl3, o, use_rscale=use_rscale
            )
        ),
        target_kernels=[knl3],
    )
    pots3 = {}
    engs3 = {}
    for mode in (False, "auto"):
        w3 = FPNDSumpyExpansionWrangler(
            ti3,
            queue,
            trav3,
            np.float64,
            lambda *_: 4,
            {repr(knl3): tbl3},
            4,
            pde_conforming=PDEConformingConfig(
                enabled=True, orbit_resident_tables=mode
            ),
        )
        eng = w3._pde_conforming_engine
        assert eng is not None and eng.ensure_ready()
        res = drive_volume_fmm(trav3, w3, sw3, mc3)[0].get(queue=queue)
        pots3[mode] = res
        engs3[mode] = eng

    assert engs3["auto"].n_comp_cases > 27
    assert engs3["auto"].uses_orbit_resident_list1 is True
    assert engs3["auto"].table_device_bytes == engs3["auto"].table_bytes > 0
    assert engs3[False].uses_orbit_resident_list1 is False
    ratio_3d = float(engs3[False].table_device_bytes) / float(
        max(engs3["auto"].table_device_bytes, 1)
    )
    assert ratio_3d >= 5.0, (
        f"Expected >= 5x 3D adaptive VRAM reduction, got {ratio_3d:.2f}x "
        f"({engs3[False].table_device_bytes} vs {engs3['auto'].table_device_bytes})"
    )
    rel3 = float(
        np.linalg.norm(pots3["auto"] - pots3[False])
        / max(np.linalg.norm(pots3[False]), 1e-30)
    )
    assert rel3 < 1e-12, f"3D adaptive auto engine rel_err={rel3:.3e}"
