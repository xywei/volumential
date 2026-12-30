# SPDX-License-Identifier: MIT
"""End-to-end accuracy, parity, and formal Loopty tests for local-ball layer solver.

Covers:
1. Formal Loopty 0.16 verification (``IslOracle`` + ``decided_facts`` and
   ``lanky.check.check_path``: 0 ``REFUTED`` across all 22 ``@kernel``s).
2. 2D circle analytic eigenfunctions (Laplace, Yukawa, Helmholtz SL/DL to
   ``1e-9``) and 2D 5-petal star curve Green's third identity + multi-RHS.
3. 3D unit sphere & torus Green's third identity, analytic eigenfunctions,
   and 3D Stokeslet single-layer identities (``S[c] = (2/3) c``, ``S[n] = 0``)
   across both ``cheb_direct`` and ``proxy_windowed`` List-1 modes.
4. Exact ``< 1e-12`` parity on the masked smooth off-ball List-1 component,
   ``< tol`` end-to-end ``cheb_direct`` vs ``proxy_windowed`` agreement, and
   QBX-equivalent reference cost benchmark sanity checks.
"""

from __future__ import annotations

import gc
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import special

import pyopencl as cl

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode import (
    LocalBallLayerConfig,
    LocalBallLayerSolver,
    apply_direct_list1,
    build_box_partition,
    eval_free_space_kernel,
    evaluate_qbx_equivalent_reference,
    make_bumpy_sphere_mesh_3d,
    make_circle_mesh_2d,
    make_sphere_mesh_3d,
    make_star_curve_mesh_2d,
    make_torus_mesh_3d,
    qbx_max_allowed_level,
)
from volumential.fmm.unified_boxcode._local_ball_kernels import (
    ALL_LOCAL_BALL_KERNELS,
)


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


_REPO_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_KERNELS_PATH = (
    _REPO_ROOT
    / "volumential"
    / "fmm"
    / "unified_boxcode"
    / "_local_ball_kernels.py"
)


@lru_cache(maxsize=1)
def _cl_ctx_queue() -> tuple[cl.Context, cl.CommandQueue]:
    """Create a module-shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


@lru_cache(maxsize=4)
def _cached_circle_mesh_2d(n_panels: int, quad_order: int, radius: float = 1.0):
    return make_circle_mesh_2d(
        n_panels=n_panels, quad_order=quad_order, radius=radius
    )


@lru_cache(maxsize=4)
def _cached_star_mesh_2d(
    n_panels: int, quad_order: int, n_petals: int = 5, amplitude: float = 0.3
):
    return make_star_curve_mesh_2d(
        n_panels=n_panels,
        quad_order=quad_order,
        n_petals=n_petals,
        amplitude=amplitude,
    )


@lru_cache(maxsize=4)
def _cached_sphere_mesh_3d(panels_per_face_side: int, quad_order: int):
    return make_sphere_mesh_3d(
        panels_per_face_side=panels_per_face_side, quad_order=quad_order
    )


@pytest.fixture(scope="module", autouse=True)
def _clear_local_ball_module_caches():
    yield
    _cached_circle_mesh_2d.cache_clear()
    _cached_star_mesh_2d.cache_clear()
    _cached_sphere_mesh_3d.cache_clear()
    _cl_ctx_queue.cache_clear()
    gc.collect()


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative :math:`L^2` error ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _greens_data_2d(
    nodes: np.ndarray,
    normals: np.ndarray,
    kernel_type: str,
    param: float,
    x0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exterior-source boundary data ``(u, du/dn)`` in 2D."""
    diff = nodes - x0[None, :]
    r = np.hypot(diff[:, 0], diff[:, 1])
    rdotn = np.sum(diff * normals, axis=1)
    if kernel_type == "laplace":
        u = -np.log(r) / (2.0 * math.pi)
        dudn = -rdotn / (2.0 * math.pi * r * r)
    elif kernel_type == "yukawa":
        u = special.k0(param * r) / (2.0 * math.pi)
        dudn = -param * special.k1(param * r) / (2.0 * math.pi * r) * rdotn
    else:
        u = 0.25j * special.hankel1(0, param * r)
        dudn = -0.25j * param * special.hankel1(1, param * r) / r * rdotn
    return u, dudn


def _greens_data_3d(
    nodes: np.ndarray,
    normals: np.ndarray,
    kernel_type: str,
    param: float,
    x0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exterior-source boundary data ``(u, du/dn)`` in 3D."""
    diff = nodes - x0[None, :]
    r = np.linalg.norm(diff, axis=1)
    rdotn = np.sum(diff * normals, axis=1)
    if kernel_type == "laplace":
        u = 1.0 / (4.0 * math.pi * r)
        dudn = -rdotn / (4.0 * math.pi * r**3)
    elif kernel_type == "yukawa":
        u = np.exp(-param * r) / (4.0 * math.pi * r)
        dudn = (
            -(1.0 + param * r)
            * np.exp(-param * r)
            * rdotn
            / (4.0 * math.pi * r**3)
        )
    else:
        u = np.exp(1j * param * r) / (4.0 * math.pi * r)
        dudn = (
            -(1.0 - 1j * param * r)
            * np.exp(1j * param * r)
            * rdotn
            / (4.0 * math.pi * r**3)
        )
    return u, dudn


# ---------------------------------------------------------------------------
# 1. Formal Loopty 0.16 Verification (IslOracle + lanky -> 0 REFUTED)
# ---------------------------------------------------------------------------


def test_local_ball_kernels_formal_verification() -> None:
    """Prove 0 REFUTED across all 28 local-ball Loopty kernels."""
    from lanky.check import check_path
    from lanky.ledger import Status
    from loopty import IslOracle, decided_facts

    assert len(ALL_LOCAL_BALL_KERNELS) == 28

    oracle = IslOracle()
    for knl in ALL_LOCAL_BALL_KERNELS:
        term_facts = decided_facts(knl.term)
        assert term_facts, f"expected facts for {knl.term.name}"
        for fact in term_facts:
            assert fact.status is not Status.REFUTED, f"{knl.term.name}: {fact}"
            if fact.status is Status.ASSUMED and fact.term is not None:
                verdict = oracle.decide(fact.term)
                assert verdict.ok, f"{knl.term.name} undecided: {fact}"

    impl_dir = _LOCAL_KERNELS_PATH.parent / "_local_ball_kernels_impl"
    for path in [_LOCAL_KERNELS_PATH, *sorted(impl_dir.glob("*.py"))]:
        report = check_path(path)
        refuted = list(report.by_status(Status.REFUTED))
        assert not refuted, f"lanky refuted facts in {path.name}: {refuted[:5]}"


# ---------------------------------------------------------------------------
# 2. 2D Circle Eigenfunctions (to 1e-9) & 5-Petal Star Green's Identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kernel_type", "param", "mode_m"),
    [
        ("laplace", 0.0, 3),
        ("yukawa", 2.0, 2),
        ("helmholtz", 3.5, 2),
    ],
)
def test_2d_circle_analytic_eigenfunctions_high_accuracy(
    kernel_type: str, param: float, mode_m: int
) -> None:
    """Verify 2D circle single- and double-layer analytic eigenvalues to 1e-9."""
    if not native_c_available():
        pytest.skip("Native-C backend required")
    _, queue = _cl_ctx_queue()
    mesh = _cached_circle_mesh_2d(48, 16, 1.0)
    theta = np.arctan2(mesh.nodes[:, 1], mesh.nodes[:, 0])
    sigma = np.cos(mode_m * theta)

    kw: dict[str, Any] = {}
    if kernel_type == "yukawa":
        kw["kappa"] = param
    elif kernel_type == "helmholtz":
        kw["helmholtz_k"] = param

    solver_sl = LocalBallLayerSolver(
        queue,
        mesh,
        LocalBallLayerConfig(
            tol=1e-9,
            kernel_type=kernel_type,  # type: ignore[arg-type]
            potential_kind="single",
            list1_mode="cheb_direct",
            level=3,
            **kw,
        ),
    )
    res_sl = solver_sl.evaluate(sigma)

    if kernel_type == "laplace":
        exact = (1.0 / (2.0 * mode_m)) * sigma
    elif kernel_type == "yukawa":
        exact = float(special.iv(mode_m, param) * special.kv(mode_m, param)) * sigma
    else:
        eig = 0.5j * math.pi * special.jv(mode_m, param) * special.hankel1(
            mode_m, param
        )
        exact = eig * sigma

    assert _rel_l2(res_sl.potential, exact) < 1e-9

    # Also verify Laplace double layer D^{pv}[1] = -1/2 on the circle
    if kernel_type == "laplace":
        solver_dl = LocalBallLayerSolver(
            queue,
            mesh,
            LocalBallLayerConfig(
                tol=1e-9,
                kernel_type="laplace",
                potential_kind="double",
                list1_mode="cheb_direct",
                level=3,
            ),
        )
        res_dl = solver_dl.evaluate(np.ones(mesh.n_nodes))
        assert _rel_l2(res_dl.potential, np.full(mesh.n_nodes, -0.5)) < 1e-9


@pytest.mark.parametrize(
    ("kernel_type", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 4.0)],
)
def test_2d_star_greens_identity_mode_parity_and_mrhs(
    kernel_type: str, param: float
) -> None:
    """Verify 2D star Green's identity, cheb_direct vs proxy_windowed, and MRHS."""
    if not native_c_available():
        pytest.skip("Native-C backend required")
    _, queue = _cl_ctx_queue()
    star = _cached_star_mesh_2d(48, 16, 5, 0.3)
    x0 = np.array([2.2, 1.6], dtype=np.float64)
    u, dudn = _greens_data_2d(star.nodes, star.normals, kernel_type, param, x0)

    kw: dict[str, Any] = {}
    if kernel_type == "yukawa":
        kw["kappa"] = param
    elif kernel_type == "helmholtz":
        kw["helmholtz_k"] = param

    sl_pots: dict[str, np.ndarray] = {}
    for mode in ("cheb_direct", "proxy_windowed"):
        s_sl = LocalBallLayerSolver(
            queue,
            star,
            LocalBallLayerConfig(
                tol=1e-6,
                kernel_type=kernel_type,  # type: ignore[arg-type]
                potential_kind="single",
                list1_mode=mode,  # type: ignore[arg-type]
                level=3,
                **kw,
            ),
        )
        s_dl = LocalBallLayerSolver(
            queue,
            star,
            LocalBallLayerConfig(
                tol=1e-6,
                kernel_type=kernel_type,  # type: ignore[arg-type]
                potential_kind="double",
                list1_mode=mode,  # type: ignore[arg-type]
                level=3,
                **kw,
            ),
        )
        r_sl = s_sl.evaluate(dudn)
        r_dl = s_dl.evaluate(u)
        assert _rel_l2(r_sl.potential - r_dl.potential, 0.5 * u) < 2e-6
        sl_pots[mode] = r_sl.potential

        # Multi-RHS (K=4) exact parity with single-RHS
        rng = np.random.default_rng(2026)
        cols = np.column_stack(
            [
                dudn,
                rng.standard_normal(star.n_nodes),
                np.sin(2.0 * star.nodes[:, 0]),
                np.cos(3.0 * star.nodes[:, 1]),
            ]
        )
        r_mrhs = s_sl.evaluate(cols)
        assert _rel_l2(r_mrhs.potential[:, 0], r_sl.potential) < 1e-12

    # End-to-end parity between cheb_direct and proxy_windowed
    assert _rel_l2(sl_pots["cheb_direct"], sl_pots["proxy_windowed"]) < 2e-6

    # Auto mode dispatch sanity check
    s_auto = LocalBallLayerSolver(
        queue,
        star,
        LocalBallLayerConfig(
            tol=1e-6,
            kernel_type=kernel_type,  # type: ignore[arg-type]
            potential_kind="single",
            list1_mode="auto",
            level=3,
            **kw,
        ),
    )
    r_auto = s_auto.evaluate(dudn)
    assert r_auto.list1_mode_used in ("cheb_direct", "proxy_windowed")
    assert _rel_l2(r_auto.potential, sl_pots["cheb_direct"]) < 2e-6


# ---------------------------------------------------------------------------
# 3. 3D Unit Sphere, Bumpy Sphere & Torus (Scalar + 3D Stokeslet)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kernel_type", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 2.5)],
)
def test_3d_sphere_eigenfunctions_and_greens_identity(
    kernel_type: str, param: float
) -> None:
    """Verify 3D unit sphere analytic eigenfunctions & Green's identity."""
    if not native_c_available():
        pytest.skip("Native-C backend required")
    _, queue = _cl_ctx_queue()
    # 12 * 4^2 * 8^2 = 12,288 nodes -> < 1e-6 accuracy across all PDEs
    sph = _cached_sphere_mesh_3d(4, 8)
    assert abs(float(np.sum(sph.quad_weights)) - 4.0 * math.pi) < 1e-11

    x0 = np.array([2.2, -1.6, 1.9], dtype=np.float64)
    u, dudn = _greens_data_3d(sph.nodes, sph.normals, kernel_type, param, x0)

    kw: dict[str, Any] = {}
    if kernel_type == "yukawa":
        kw["kappa"] = param
    elif kernel_type == "helmholtz":
        kw["helmholtz_k"] = param

    ones = np.ones(sph.n_nodes, dtype=np.float64)
    if kernel_type == "laplace":
        eig0: float | complex = 1.0
    elif kernel_type == "yukawa":
        eig0 = (1.0 - math.exp(-2.0 * param)) / (2.0 * param)
    else:
        eig0 = (np.exp(2j * param) - 1.0) / (2j * param)

    pots_sl: dict[str, np.ndarray] = {}
    for mode in ("cheb_direct", "proxy_windowed"):
        s_sl = LocalBallLayerSolver(
            queue,
            sph,
            LocalBallLayerConfig(
                tol=1e-6,
                kernel_type=kernel_type,  # type: ignore[arg-type]
                potential_kind="single",
                list1_mode=mode,  # type: ignore[arg-type]
                level=3,
                **kw,
            ),
        )
        r_one = s_sl.evaluate(ones)
        assert _rel_l2(r_one.potential, np.full(sph.n_nodes, eig0)) < 5e-6

        r_sl = s_sl.evaluate(dudn)
        pots_sl[mode] = r_sl.potential
        if mode == "cheb_direct":
            s_dl = LocalBallLayerSolver(
                queue,
                sph,
                LocalBallLayerConfig(
                    tol=1e-6,
                    kernel_type=kernel_type,  # type: ignore[arg-type]
                    potential_kind="double",
                    list1_mode=mode,
                    level=3,
                    **kw,
                ),
            )
            r_dl = s_dl.evaluate(u)
            assert _rel_l2(r_sl.potential - r_dl.potential, 0.5 * u) < 5e-6

    assert _rel_l2(pots_sl["cheb_direct"], pots_sl["proxy_windowed"]) < 5e-6


def test_3d_sphere_and_torus_stokeslet_and_greens() -> None:
    """Verify 3D Stokeslet (S[c]=(2/3)c, S[n]=0, MRHS) on sphere & torus."""
    if not native_c_available():
        pytest.skip("Native-C backend required")
    _, queue = _cl_ctx_queue()

    # 1. Unit sphere Stokeslet: both cheb_direct and proxy_windowed + MRHS K=3
    sph = _cached_sphere_mesh_3d(4, 8)
    c_vec = np.tile(np.array([1.0, -0.5, 0.25]), (sph.n_nodes, 1))
    mrhs_f = np.stack([c_vec, sph.normals, 0.5 * c_vec + sph.normals], axis=-1)

    st_pots: dict[str, np.ndarray] = {}
    for mode in ("cheb_direct", "proxy_windowed"):
        s_st = LocalBallLayerSolver(
            queue,
            sph,
            LocalBallLayerConfig(
                tol=1e-6,
                kernel_type="stokeslet",
                potential_kind="stokeslet",
                list1_mode=mode,  # type: ignore[arg-type]
                level=3,
            ),
        )
        r_c = s_st.evaluate(c_vec)
        r_n = s_st.evaluate(sph.normals)
        assert _rel_l2(r_c.potential, (2.0 / 3.0) * c_vec) < 5e-6
        assert (
            float(np.linalg.norm(r_n.potential) / np.linalg.norm(sph.normals))
            < 5e-6
        )
        st_pots[mode] = r_c.potential

        r_mrhs = s_st.evaluate(mrhs_f)
        assert _rel_l2(r_mrhs.potential[:, :, 0], r_c.potential) < 1e-12
        # Column 1 is the S[n] = 0 nullspace vector (norm ~1e-7); normalize by
        # the O(1) velocity scale so machine-epsilon differences stay < 1e-12.
        null_diff = float(np.linalg.norm(r_mrhs.potential[:, :, 1] - r_n.potential))
        vel_scale = max(float(np.linalg.norm(r_c.potential)), 1e-30)
        assert null_diff / vel_scale < 1e-12

    assert _rel_l2(st_pots["cheb_direct"], st_pots["proxy_windowed"]) < 5e-6

    # 2. 3D Torus: Laplace Green's identity + Stokeslet S[n] = 0
    tor = make_torus_mesh_3d(n_u=20, n_v=12, quad_order=8)
    x0 = np.array([2.4, -1.8, 1.7], dtype=np.float64)
    u_t, dudn_t = _greens_data_3d(tor.nodes, tor.normals, "laplace", 0.0, x0)
    s_sl_t = LocalBallLayerSolver(
        queue,
        tor,
        LocalBallLayerConfig(
            tol=1e-6,
            kernel_type="laplace",
            potential_kind="single",
            list1_mode="cheb_direct",
            level=3,
        ),
    )
    s_dl_t = LocalBallLayerSolver(
        queue,
        tor,
        LocalBallLayerConfig(
            tol=1e-6,
            kernel_type="laplace",
            potential_kind="double",
            list1_mode="cheb_direct",
            level=3,
        ),
    )
    assert (
        _rel_l2(
            s_sl_t.evaluate(dudn_t).potential - s_dl_t.evaluate(u_t).potential,
            0.5 * u_t,
        )
        < 5e-6
    )

    s_st_t = LocalBallLayerSolver(
        queue,
        tor,
        LocalBallLayerConfig(
            tol=1e-6,
            kernel_type="stokeslet",
            potential_kind="stokeslet",
            list1_mode="cheb_direct",
            level=3,
        ),
    )
    r_st_n = s_st_t.evaluate(tor.normals)
    assert (
        float(np.linalg.norm(r_st_n.potential) / np.linalg.norm(tor.normals))
        < 5e-6
    )

    # 3. Bumpy sphere geometry smoke & Green's identity
    bumpy = make_bumpy_sphere_mesh_3d(
        panels_per_face_side=4, quad_order=8, amplitude=0.12
    )
    u_b, dudn_b = _greens_data_3d(bumpy.nodes, bumpy.normals, "laplace", 0.0, x0)
    s_sl_b = LocalBallLayerSolver(
        queue,
        bumpy,
        LocalBallLayerConfig(
            tol=1e-6,
            kernel_type="laplace",
            potential_kind="single",
            list1_mode="cheb_direct",
            level=3,
        ),
    )
    s_dl_b = LocalBallLayerSolver(
        queue,
        bumpy,
        LocalBallLayerConfig(
            tol=1e-6,
            kernel_type="laplace",
            potential_kind="double",
            list1_mode="cheb_direct",
            level=3,
        ),
    )
    assert (
        _rel_l2(
            s_sl_b.evaluate(dudn_b).potential - s_dl_b.evaluate(u_b).potential,
            0.5 * u_b,
        )
        < 1e-5
    )


# ---------------------------------------------------------------------------
# 4. Exact < 1e-12 Smooth Off-Ball Mask Parity & QBX-Equivalent Reference
# ---------------------------------------------------------------------------


def test_masked_off_ball_exact_parity_and_qbx_reference() -> None:
    """Verify < 1e-12 smooth masked-direct parity and QBX reference sanity."""
    if not native_c_available():
        pytest.skip("Native-C backend required")
    _, queue = _cl_ctx_queue()

    # 1. Exact < 1e-12 parity on r >= r_ball masked direct List-1
    rng = np.random.default_rng(1405)
    for dim, ktype, param in (
        (2, "laplace", 0.0),
        (2, "helmholtz", 3.0),
        (3, "laplace", 0.0),
        (3, "yukawa", 2.0),
        (3, "helmholtz", 3.0),
    ):
        pts = rng.uniform(0.05, 0.95, size=(120, dim))
        part = build_box_partition(
            pts, level=1, domain_lo=np.zeros(dim), domain_width=1.0
        )
        w = rng.standard_normal(len(pts))
        r_ball = 0.12
        u_mask, _ = apply_direct_list1(
            part,
            w,
            kernel_type=ktype,  # type: ignore[arg-type]
            param=param,
            backend="loopty-c",
            tol=None,
            min_r=r_ball,
        )
        diff = part.pts_sorted[:, None, :] - part.pts_sorted[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        keep = dist > r_ball
        safe = np.where(keep, dist, 1.0)
        k_ref = np.where(
            keep,
            eval_free_space_kernel(
                safe, dim=dim, kernel_type=ktype, param=param  # type: ignore[arg-type]
            ),
            0.0,
        )
        u_ref = k_ref @ w
        assert _rel_l2(u_mask, u_ref) < 1e-12

    # 2. Honest synthetic QBX cost-model sanity check & clearance bounds
    coarse_circle = make_circle_mesh_2d(n_panels=4, quad_order=16)
    assert qbx_max_allowed_level(coarse_circle) < 2
    with pytest.raises(ValueError, match="qbx_max_allowed_level"):
        evaluate_qbx_equivalent_reference(
            queue, coarse_circle, np.ones(coarse_circle.n_nodes), n_repeats=1
        )

    star = make_star_curve_mesh_2d(n_panels=32, quad_order=16)
    l_max_2d = qbx_max_allowed_level(star)
    assert l_max_2d >= 2
    with pytest.raises(ValueError, match="clearance bounds"):
        evaluate_qbx_equivalent_reference(
            queue, star, np.ones(star.n_nodes), level=l_max_2d + 1, n_repeats=1
        )

    qbx_2d = evaluate_qbx_equivalent_reference(
        queue,
        star,
        np.ones((star.n_nodes, 4)),
        kernel_type="laplace",
        tol=1e-6,
        n_repeats=1,
    )
    assert qbx_2d.model_label == "qbx_synthetic_arithmetic_model"
    assert qbx_2d.level_qbx <= qbx_2d.level_qbx_max
    assert qbx_2d.n_stage2_sources == 4 * star.n_nodes
    assert qbx_2d.timing_ms["total_ms"] > 0.0

    sph = make_sphere_mesh_3d(panels_per_face_side=4, quad_order=4)
    assert qbx_max_allowed_level(sph) >= 2
    qbx_3d = evaluate_qbx_equivalent_reference(
        queue,
        sph,
        np.ones(sph.n_nodes),
        kernel_type="laplace",
        tol=1e-6,
        n_repeats=1,
    )
    assert qbx_3d.model_label == "qbx_synthetic_arithmetic_model"
    assert qbx_3d.n_stage2_sources == 4 * sph.n_nodes
    assert qbx_3d.timing_ms["total_ms"] > 0.0

    # 3. Explicit r_ball > h clamping & multi-RHS double-layer parity
    circ = make_circle_mesh_2d(n_panels=32, quad_order=16, radius=1.0)
    s_clamp = LocalBallLayerSolver(
        queue,
        circ,
        LocalBallLayerConfig(
            tol=1e-6,
            kernel_type="laplace",
            potential_kind="single",
            list1_mode="cheb_direct",
            level=6,
            r_ball=0.15,
        ),
    )
    assert s_clamp.r_ball < s_clamp.partition.h
    theta = np.arctan2(circ.nodes[:, 1], circ.nodes[:, 0])
    sig = np.cos(2.0 * theta)
    assert _rel_l2(s_clamp.evaluate(sig).potential, 0.25 * sig) < 1e-6

    for mode in ("cheb_direct", "proxy_windowed"):
        s_dl = LocalBallLayerSolver(
            queue,
            star,
            LocalBallLayerConfig(
                tol=1e-6,
                kernel_type="laplace",
                potential_kind="double",
                list1_mode=mode,
                level=3,
            ),
        )
        d0 = np.ones(star.n_nodes, dtype=np.float64)
        d1 = np.cos(star.nodes[:, 0])
        r0 = s_dl.evaluate(d0)
        r1 = s_dl.evaluate(d1)
        rm = s_dl.evaluate(np.column_stack([d0, d1]))
        assert rm.potential.shape == (star.n_nodes, 2)
        assert rm.metrics["n_rhs"] == 2
        assert _rel_l2(rm.potential[:, 0], r0.potential) < 1e-12
        assert _rel_l2(rm.potential[:, 1], r1.potential) < 1e-12


def test_2d_stokeslet_circle_star_and_pure_cpu_parity() -> None:
    """Verify 2D Stokeslet (S[c]=(1/4)c, S[n]=0, MRHS) and queue=None parity."""
    if not native_c_available():
        pytest.skip("Native-C backend required")
    _, queue = _cl_ctx_queue()

    # 1. Unit circle: S[c] = (1/4) c, S[n] = 0 across cheb_direct & proxy_windowed
    circ = _cached_circle_mesh_2d(32, 16, 1.0)
    c_vec = np.tile(np.array([1.2, -0.7]), (circ.n_nodes, 1))
    mrhs_f = np.stack([c_vec, circ.normals, 0.5 * c_vec - circ.normals], axis=-1)

    pots: dict[str, np.ndarray] = {}
    for mode in ("cheb_direct", "proxy_windowed"):
        s_st = LocalBallLayerSolver(
            queue,
            circ,
            LocalBallLayerConfig(
                tol=1e-6,
                kernel_type="stokeslet",
                potential_kind="stokeslet",
                list1_mode=mode,  # type: ignore[arg-type]
                level=3,
            ),
        )
        r_c = s_st.evaluate(c_vec)
        r_n = s_st.evaluate(circ.normals)
        assert _rel_l2(r_c.potential, 0.25 * c_vec) < 5e-6
        assert (
            float(np.linalg.norm(r_n.potential) / np.linalg.norm(circ.normals))
            < 5e-6
        )
        pots[mode] = r_c.potential

        r_m = s_st.evaluate(mrhs_f)
        assert r_m.potential.shape == (circ.n_nodes, 2, 3)
        assert _rel_l2(r_m.potential[:, :, 0], r_c.potential) < 1e-12
        vel_scale = max(float(np.linalg.norm(r_c.potential)), 1e-30)
        assert (
            float(np.linalg.norm(r_m.potential[:, :, 1] - r_n.potential))
            / vel_scale
            < 1e-12
        )

    assert _rel_l2(pots["cheb_direct"], pots["proxy_windowed"]) < 5e-6

    # 2. Pure-CPU (queue=None, level=3) parity on 2D star Stokeslet
    star = _cached_star_mesh_2d(32, 16, 5, 0.3)
    f_star = np.column_stack(
        [np.cos(2.0 * star.nodes[:, 0]), np.sin(3.0 * star.nodes[:, 1])]
    )
    cfg = LocalBallLayerConfig(
        tol=1e-6,
        kernel_type="stokeslet",
        potential_kind="stokeslet",
        list1_mode="cheb_direct",
        level=3,
    )
    r_cpu = LocalBallLayerSolver(None, star, cfg).evaluate(f_star)
    r_ocl = LocalBallLayerSolver(queue, star, cfg).evaluate(f_star)
    assert _rel_l2(r_cpu.potential, r_ocl.potential) < 2e-6
    r_cpu_n = LocalBallLayerSolver(None, star, cfg).evaluate(star.normals)
    assert (
        float(np.linalg.norm(r_cpu_n.potential) / np.linalg.norm(star.normals))
        < 5e-6
    )
