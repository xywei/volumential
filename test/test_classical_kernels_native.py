"""Tests for compiled C99+OpenMP classical FMM kernels and derivative matrix."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import inspect
import stat
import sys

import numpy as np
import pytest

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveTreeConfig,
    adaptive_native_c_available,
)
from volumential.fmm.classical_kernels_native import (
    AdaptiveBiharmonic2DFMM,
    AdaptiveClassicalFMM,
    AdaptiveMaxwell3DFMM,
    AdaptiveStokes2DFMM,
    AdaptiveStokes3DFMM,
    _classical_cache_dir,
    biharmonic2d_direct_eval,
    biharmonic2d_goursat_direct_eval,
    classical_direct_eval,
    em3d_direct_eval,
    maxwell3d_direct_eval,
    stokes2d_direct_eval,
    stokes3d_direct_eval,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Compute relative L2 error with a zero-safe denominator."""
    denom = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / max(1.0e-30, denom))


def _release_classical_kernel_ir_and_caches() -> None:
    """Release heavy Loopty kernel IR / ISL graphs and operator caches between tests.

    Compiled native shared libraries remain warm in Loopty's on-disk cache and
    the SHA-256 verified classical AOT library holder, while evicting traced
    ``Term`` / ``islpy`` C-heap graphs and 3D M2M/M2L operator caches prevents
    monotonic multi-GiB RSS growth across the 36 tests in this module.
    """
    from loopty.ir.kernel import Kernel as LooptyKernel

    for mod_name in (
        "volumential.fmm._classical_kernels",
        "volumential.fmm._adaptive_fmm_kernels",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for obj in list(vars(mod).values()):
            if isinstance(obj, LooptyKernel):
                for spec in list(getattr(obj, "_specializations", {}).values()):
                    for attr in ("_term", "_facts", "_lir_lowered_cache"):
                        with contextlib.suppress(Exception):
                            setattr(spec, attr, None)
                with contextlib.suppress(Exception):
                    obj._specializations.clear()
                for attr in ("_term", "_facts", "_lir_lowered_cache"):
                    with contextlib.suppress(Exception):
                        setattr(obj, attr, None)

    prefixes = (
        "volumential.fmm.classical_kernels_native",
        "volumential.fmm.adaptive_native_fmm",
        "volumential.fmm._classical_kernels",
        "volumential.fmm._adaptive_fmm_kernels",
        "loopty.verify.decided",
        "loopty.backends.build_cache",
        "loopty.ir.flow",
        "loopty.schedule.space",
    )
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith(prefixes):
            continue
        for attr_name, obj in list(vars(mod).items()):
            if inspect.getattr_static(obj, "cache_clear", None) is not None:
                cc = getattr(obj, "cache_clear", None)
                if callable(cc):
                    with contextlib.suppress(Exception):
                        cc()
            elif attr_name in (
                "_KNOWN",
                "_MEMORY_CACHE",
                "_TERM_DIGEST_CACHE",
            ) and isinstance(obj, dict):
                with contextlib.suppress(Exception):
                    obj.clear()

    gc.collect()
    if sys.platform == "linux":
        with contextlib.suppress(Exception):
            ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(autouse=True)
def _release_classical_memory_after_test():
    """Keep per-worker RSS bounded across heavy 3D classical FMM tests."""
    yield
    _release_classical_kernel_ir_and_caches()


def _clustered_points(dim: int, n: int, seed: int) -> np.ndarray:
    """Generate a non-uniform clustered point cloud exercising adaptive Lists 1-4."""
    rng = np.random.default_rng(seed)
    n_unif = n // 2
    n_c1 = n // 4
    n_c2 = n - n_unif - n_c1
    p0 = rng.uniform(-1.0, 1.0, (dim, n_unif))
    c1 = np.full((dim, 1), -0.45)
    c2 = np.full((dim, 1), 0.55)
    p1 = c1 + 0.12 * rng.standard_normal((dim, n_c1))
    p2 = c2 + 0.08 * rng.standard_normal((dim, n_c2))
    pts = np.concatenate([p0, p1, p2], axis=1)
    return np.ascontiguousarray(np.clip(pts, -1.0, 1.0), dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Pillar 1: 2D & 3D Laplace / Yukawa / Helmholtz with Hessian (pg = 1, 2, 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kernel", "kwargs", "tol"),
    [
        ("laplace", {}, 1.0e-6),
        ("laplace", {}, 1.0e-12),
        ("yukawa", {"kappa": 1.4}, 1.0e-9),
        ("helmholtz", {"helmholtz_k": 2.1}, 1.0e-9),
        ("helmholtz", {"helmholtz_k": 1.8 + 0.5j}, 1.0e-6),
        ("helmholtz", {"helmholtz_k": 1.8 + 0.5j}, 1.0e-12),
    ],
)
def test_classical_2d_hessian_all_kernels_and_tolerances(
    kernel: str,
    kwargs: dict[str, object],
    tol: float,
) -> None:
    """Verify 2D Laplace, Yukawa, and real/complex Helmholtz pg=3."""
    rng = np.random.default_rng(101)
    n_src, n_tgt = 240, 200
    src = _clustered_points(2, n_src, seed=11)
    tgt = _clustered_points(2, n_tgt, seed=12)
    is_cplx = kernel == "helmholtz"
    q = rng.standard_normal(n_src)
    d = rng.standard_normal((2, n_src))
    if is_cplx:
        q = q + 1j * rng.standard_normal(n_src)
        d = d + 1j * rng.standard_normal((2, n_src))

    p_ref, g_ref, h_ref = classical_direct_eval(
        src,
        targets=tgt,
        charges=q,
        dipoles=d,
        kernel=kernel,
        pg=3,
        **kwargs,  # type: ignore[arg-type]
    )
    assert g_ref is not None and h_ref is not None

    cfg = AdaptiveTreeConfig(max_leaf_size=16)
    fmm = AdaptiveClassicalFMM(
        src, tgt, kernel=kernel, tol=tol, config=cfg, **kwargs
    )  # type: ignore[arg-type]
    res = fmm.evaluate(
        charges=q, dipoles=d, pg=3, list3_p2p_threshold=0, list4_p2p_threshold=0
    )
    assert res.grad is not None and res.hess is not None

    # Margin accounts for dipole + 2nd derivative amplification on clustered clouds
    bound = max(5.0 * tol, 1.0e-11)
    assert _rel_l2(res.pot, p_ref) < bound
    assert _rel_l2(res.grad, g_ref) < 5.0 * bound
    assert _rel_l2(res.hess, h_ref) < 25.0 * bound

    # Verify exact PDE identity for Hessian trace at targets away from sources
    lap_u = res.hess[0] + res.hess[2]
    if kernel == "laplace":
        assert (
            np.linalg.norm(lap_u) / max(1.0, float(np.linalg.norm(res.hess)))
            < 1.0e-10
        )
    elif kernel == "yukawa":
        kappa = float(kwargs["kappa"])  # type: ignore[arg-type]
        assert _rel_l2(lap_u, (kappa * kappa) * res.pot) < 25.0 * bound
    else:
        k = complex(kwargs["helmholtz_k"])  # type: ignore[arg-type]
        assert _rel_l2(lap_u, -(k * k) * res.pot) < 25.0 * bound


@pytest.mark.parametrize(
    ("kernel", "kwargs", "tol"),
    [
        ("laplace", {}, 1.0e-6),
        ("laplace", {}, 1.0e-12),
        ("yukawa", {"kappa": 1.3}, 1.0e-9),
        ("helmholtz", {"helmholtz_k": 1.9}, 1.0e-9),
        ("helmholtz", {"helmholtz_k": 1.5 + 0.4j}, 1.0e-6),
        ("helmholtz", {"helmholtz_k": 1.5 + 0.4j}, 1.0e-12),
    ],
)
def test_classical_3d_hessian_all_kernels_and_vertical_z_axis(
    kernel: str,
    kwargs: dict[str, object],
    tol: float,
) -> None:
    """Verify 3D pg=3 kernels across tolerances including vertical z-axis targets."""
    rng = np.random.default_rng(202)
    n_src = 260
    src = rng.uniform(-1.0, 1.0, (3, n_src))
    tgt = rng.uniform(-1.0, 1.0, (3, n_src))
    # Explicit vertical z-axis source/target pairs (dx = dy = 0, dz != 0)
    src[:, :16] = np.vstack(
        [np.zeros(16), np.zeros(16), np.linspace(-0.85, 0.85, 16)]
    )
    tgt[:, :16] = np.vstack(
        [np.zeros(16), np.zeros(16), np.linspace(-0.90, 0.90, 16)]
    )

    is_cplx = kernel == "helmholtz"
    q = rng.standard_normal(n_src)
    d = rng.standard_normal((3, n_src))
    if is_cplx:
        q = q + 1j * rng.standard_normal(n_src)
        d = d + 1j * rng.standard_normal((3, n_src))

    p_ref, g_ref, h_ref = classical_direct_eval(
        src,
        targets=tgt,
        charges=q,
        dipoles=d,
        kernel=kernel,
        pg=3,
        **kwargs,  # type: ignore[arg-type]
    )
    assert g_ref is not None and h_ref is not None

    cfg = AdaptiveTreeConfig(max_leaf_size=24)
    fmm = AdaptiveClassicalFMM(
        src, tgt, kernel=kernel, tol=tol, config=cfg, **kwargs
    )  # type: ignore[arg-type]
    res = fmm.evaluate(charges=q, dipoles=d, pg=3)
    assert res.grad is not None and res.hess is not None
    assert np.all(np.isfinite(res.pot))
    assert np.all(np.isfinite(res.grad))
    assert np.all(np.isfinite(res.hess))

    # Relative L2 accuracy (including vertical z-axis slice)
    bound = 1.0e-10 if tol <= 1.0e-11 else 5.0 * tol
    assert _rel_l2(res.pot, p_ref) < bound
    assert _rel_l2(res.grad, g_ref) < 5.0 * bound
    assert _rel_l2(res.hess, h_ref) < 20.0 * bound
    assert _rel_l2(res.pot[:16], p_ref[:16]) < 5.0 * bound
    assert _rel_l2(res.hess[:, :16], h_ref[:, :16]) < 50.0 * bound

    # PDE trace identity: u_xx + u_yy + u_zz == {0, kappa^2 u, -k^2 u}
    lap_u = res.hess[0] + res.hess[3] + res.hess[5]
    if kernel == "laplace":
        assert (
            np.linalg.norm(lap_u) / max(1.0, float(np.linalg.norm(res.hess)))
            < 1.0e-9
        )
    elif kernel == "yukawa":
        kappa = float(kwargs["kappa"])  # type: ignore[arg-type]
        assert _rel_l2(lap_u, (kappa * kappa) * res.pot) < 50.0 * bound
    else:
        k = complex(kwargs["helmholtz_k"])  # type: ignore[arg-type]
        assert _rel_l2(lap_u, -(k * k) * res.pot) < 50.0 * bound


@pytest.mark.parametrize(
    ("dim", "kernel", "kwargs"),
    [
        (2, "laplace", {}),
        (2, "helmholtz", {"helmholtz_k": 1.6 + 0.3j}),
        (3, "laplace", {}),
        (3, "yukawa", {"kappa": 1.1}),
        (3, "helmholtz", {"helmholtz_k": 1.6 + 0.3j}),
    ],
)
def test_classical_c_vs_numpy_parity_nd_and_modes(
    dim: int,
    kernel: str,
    kwargs: dict[str, object],
) -> None:
    """Verify C vs NumPy parity for charges, dipoles, nd=2, src==tgt, pg=1..3."""
    if not adaptive_native_c_available():
        pytest.skip("C99 compiler unavailable")
    rng = np.random.default_rng(303 + dim)
    n = 36 if dim == 2 else 24
    src = _clustered_points(dim, n, seed=31 + dim)
    is_cplx = kernel == "helmholtz"
    nd = 2
    q = rng.standard_normal((nd, n))
    d = rng.standard_normal((nd, dim, n))
    if is_cplx:
        q = q + 1j * rng.standard_normal((nd, n))
        d = d + 1j * rng.standard_normal((nd, dim, n))

    cfg_c = AdaptiveTreeConfig(max_leaf_size=6, backend="c")
    cfg_np = AdaptiveTreeConfig(max_leaf_size=6, backend="numpy")
    fmm_c = AdaptiveClassicalFMM(
        src,
        kernel=kernel,
        tol=1.0e-6,
        config=cfg_c,
        **kwargs,  # type: ignore[arg-type]
    )
    fmm_np = AdaptiveClassicalFMM(
        src,
        kernel=kernel,
        tol=1.0e-6,
        config=cfg_np,
        **kwargs,  # type: ignore[arg-type]
    )

    # Charges only pg=1, dipoles only pg=2, charges+dipoles pg=3 (pure M2P/P2L)
    r1_c = fmm_c.evaluate(
        charges=q, pg=1, list3_p2p_threshold=0, list4_p2p_threshold=0
    )
    r1_np = fmm_np.evaluate(charges=q, pg=1)
    assert r1_c.grad is None and r1_c.hess is None
    assert _rel_l2(r1_c.pot, r1_np.pot) < 1.0e-11

    r2_c = fmm_c.evaluate(
        dipoles=d, pg=2, list3_p2p_threshold=0, list4_p2p_threshold=0
    )
    r2_np = fmm_np.evaluate(dipoles=d, pg=2)
    assert r2_c.grad is not None and r2_np.grad is not None and r2_c.hess is None
    assert _rel_l2(r2_c.pot, r2_np.pot) < 1.0e-11
    assert _rel_l2(r2_c.grad, r2_np.grad) < 1.0e-11

    r3_c = fmm_c.evaluate(
        charges=q, dipoles=d, pg=3, list3_p2p_threshold=0, list4_p2p_threshold=0
    )
    r3_np = fmm_np.evaluate(charges=q, dipoles=d, pg=3)
    assert r3_c.grad is not None and r3_np.grad is not None
    assert r3_c.hess is not None and r3_np.hess is not None
    assert _rel_l2(r3_c.pot, r3_np.pot) < 1.0e-11
    assert _rel_l2(r3_c.grad, r3_np.grad) < 1.0e-11
    assert _rel_l2(r3_c.hess, r3_np.hess) < 1.0e-11

    # Direct C vs NumPy parity too
    p_dc, g_dc, h_dc = classical_direct_eval(
        src,
        charges=q,
        dipoles=d,
        kernel=kernel,
        pg=3,
        backend="c",
        **kwargs,  # type: ignore[arg-type]
    )
    p_dn, g_dn, h_dn = classical_direct_eval(
        src,
        charges=q,
        dipoles=d,
        kernel=kernel,
        pg=3,
        backend="numpy",
        **kwargs,  # type: ignore[arg-type]
    )
    assert (
        g_dc is not None
        and g_dn is not None
        and h_dc is not None
        and h_dn is not None
    )
    assert _rel_l2(p_dc, p_dn) < 1.0e-13
    assert _rel_l2(g_dc, g_dn) < 1.0e-13
    assert _rel_l2(h_dc, h_dn) < 1.0e-13


def test_classical_finite_difference_gradient_and_hessian_3d() -> None:
    """Verify analytical gradient and symmetric Hessian via finite differences."""
    rng = np.random.default_rng(404)
    src = rng.uniform(-1.0, 1.0, (3, 40))
    q = rng.standard_normal(40) + 1j * rng.standard_normal(40)
    d = rng.standard_normal((3, 40)) + 1j * rng.standard_normal((3, 40))
    x0 = np.array([[0.17], [-0.23], [0.31]], dtype=np.float64)
    eps = 1.0e-5

    _, g0, h0 = classical_direct_eval(
        src,
        targets=x0,
        charges=q,
        dipoles=d,
        kernel="helmholtz",
        helmholtz_k=1.7 + 0.2j,
        pg=3,
    )
    assert g0 is not None and h0 is not None
    g_fd = np.zeros((3, 1), dtype=np.complex128)
    h_fd = np.zeros((3, 3), dtype=np.complex128)
    for a in range(3):
        dx = np.zeros((3, 1), dtype=np.float64)
        dx[a, 0] = eps
        pp, gp, _ = classical_direct_eval(
            src,
            targets=x0 + dx,
            charges=q,
            dipoles=d,
            kernel="helmholtz",
            helmholtz_k=1.7 + 0.2j,
            pg=2,
        )
        pm, gm, _ = classical_direct_eval(
            src,
            targets=x0 - dx,
            charges=q,
            dipoles=d,
            kernel="helmholtz",
            helmholtz_k=1.7 + 0.2j,
            pg=2,
        )
        assert gp is not None and gm is not None
        g_fd[a, 0] = (pp[0] - pm[0]) / (2.0 * eps)
        h_fd[a, :] = (gp[:, 0] - gm[:, 0]) / (2.0 * eps)

    h_sym = np.array(
        [h_fd[0, 0], h_fd[0, 1], h_fd[0, 2], h_fd[1, 1], h_fd[1, 2], h_fd[2, 2]]
    )
    assert _rel_l2(g0, g_fd) < 1.0e-9
    assert _rel_l2(h0[:, 0], h_sym) < 1.0e-8
    assert _rel_l2(h_fd, h_fd.T) < 1.0e-9


# ---------------------------------------------------------------------------
# 2. Pillar 2: 3D Stokes FMM (AdaptiveStokes3DFMM)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("same_pts", "tol"),
    [(True, 1.0e-6), (False, 1.0e-6), (True, 1.0e-9)],
)
def test_stokes3d_fmm_stokeslet_stresslet_and_incompressibility(
    same_pts: bool,
    tol: float,
) -> None:
    """Verify 3D Stokes FMM velocity, pressure, velocity gradient, and div(u)=0."""
    rng = np.random.default_rng(505)
    n_src, n_tgt = 220, 180
    src = _clustered_points(3, n_src, seed=51)
    tgt = None if same_pts else _clustered_points(3, n_tgt, seed=52)
    forces = rng.standard_normal((3, n_src))
    doublets = rng.standard_normal((3, n_src))
    normals = rng.standard_normal((3, n_src))
    visc = 1.7

    v_ref, p_ref, g_ref = stokes3d_direct_eval(
        src,
        targets=tgt,
        forces=forces,
        doublets=doublets,
        normals=normals,
        pg=2,
        viscosity=visc,
    )
    assert p_ref is not None and g_ref is not None

    cfg = AdaptiveTreeConfig(max_leaf_size=18)
    fmm = AdaptiveStokes3DFMM(src, tgt, tol=tol, viscosity=visc, config=cfg)
    res = fmm.evaluate(forces=forces, doublets=doublets, normals=normals, pg=2)
    assert res.pressure is not None and res.grad is not None

    assert _rel_l2(res.vel, v_ref) < 20.0 * tol
    assert _rel_l2(res.pressure, p_ref) < 30.0 * tol
    assert _rel_l2(res.grad, g_ref) < 120.0 * tol

    # Incompressibility: div(u) = du_x/dx + du_y/dy + du_z/dz == 0
    div_u = res.grad[0, 0] + res.grad[1, 1] + res.grad[2, 2]
    assert np.linalg.norm(div_u) / max(1.0, float(np.linalg.norm(res.grad))) < 1.0e-9

    # pg=1 with include_pressure=False and forces-only / stresslet-only modes
    r_f = fmm.evaluate(forces=forces, pg=1, include_pressure=False)
    assert r_f.pressure is None and r_f.grad is None
    vf_ref, _, _ = stokes3d_direct_eval(
        src, targets=tgt, forces=forces, pg=1, include_pressure=False, viscosity=visc
    )
    assert _rel_l2(r_f.vel, vf_ref) < 5.0 * tol


def test_stokes3d_c_vs_numpy_parity_nd() -> None:
    """Verify 3D Stokes C99 vs NumPy fallback parity with nd=2."""
    if not adaptive_native_c_available():
        pytest.skip("C99 compiler unavailable")
    rng = np.random.default_rng(506)
    src = _clustered_points(3, 28, seed=53)
    forces = rng.standard_normal((2, 3, 28))
    doublets = rng.standard_normal((2, 3, 28))
    normals = rng.standard_normal((2, 3, 28))
    rc = AdaptiveStokes3DFMM(
        src,
        tol=1.0e-6,
        viscosity=1.25,
        config=AdaptiveTreeConfig(max_leaf_size=6, backend="c"),
    ).evaluate(
        forces=forces,
        doublets=doublets,
        normals=normals,
        pg=2,
        list3_p2p_threshold=0,
        list4_p2p_threshold=0,
    )
    rn = AdaptiveStokes3DFMM(
        src,
        tol=1.0e-6,
        viscosity=1.25,
        config=AdaptiveTreeConfig(max_leaf_size=6, backend="numpy"),
    ).evaluate(forces=forces, doublets=doublets, normals=normals, pg=2)
    assert rc.pressure is not None and rn.pressure is not None
    assert rc.grad is not None and rn.grad is not None
    assert _rel_l2(rc.vel, rn.vel) < 1.0e-11
    assert _rel_l2(rc.pressure, rn.pressure) < 1.0e-11
    assert _rel_l2(rc.grad, rn.grad) < 1.0e-11


# ---------------------------------------------------------------------------
# 3. Pillar 3: 3D Maxwell FMM (AdaptiveMaxwell3DFMM)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("helmholtz_k", "same_pts"),
    [(0.0, True), (2.0, False), (1.8 + 0.4j, True), (1.8 + 0.4j, False)],
)
def test_maxwell3d_physical_and_em3d_parity(
    helmholtz_k: complex, same_pts: bool
) -> None:
    """Verify 3D Maxwell (E, H) and emfmm3d (E, curlE, divE) at k=0, real, cplx."""
    rng = np.random.default_rng(606)
    n_src, n_tgt = 180, 160
    src = _clustered_points(3, n_src, seed=61)
    tgt = None if same_pts else _clustered_points(3, n_tgt, seed=62)
    j_cur = rng.standard_normal((3, n_src)) + 1j * rng.standard_normal((3, n_src))
    m_cur = rng.standard_normal((3, n_src)) + 1j * rng.standard_normal((3, n_src))
    q_e = rng.standard_normal(n_src) + 1j * rng.standard_normal(n_src)
    q_m = rng.standard_normal(n_src) + 1j * rng.standard_normal(n_src)

    tol = 1.0e-6
    cfg = AdaptiveTreeConfig(max_leaf_size=18)
    fmm = AdaptiveMaxwell3DFMM(
        src, tgt, helmholtz_k=helmholtz_k, tol=tol, config=cfg
    )

    # Physical (E, H)
    e_ref, h_ref = maxwell3d_direct_eval(
        src,
        targets=tgt,
        e_current=j_cur,
        h_current=m_cur,
        e_charge=q_e,
        h_charge=q_m,
        helmholtz_k=helmholtz_k,
    )
    res_eh = fmm.evaluate(
        e_current=j_cur, h_current=m_cur, e_charge=q_e, h_charge=q_m
    )
    assert e_ref is not None and h_ref is not None
    assert res_eh.e_field is not None and res_eh.h_field is not None
    assert _rel_l2(res_eh.e_field, e_ref) < 20.0 * tol
    assert _rel_l2(res_eh.h_field, h_ref) < 20.0 * tol

    # FMM3D emfmm3d (E, curl E, div E)
    e2_ref, curl_ref, div_ref = em3d_direct_eval(
        src,
        targets=tgt,
        h_current=m_cur,
        e_current=j_cur,
        e_charge=q_e,
        helmholtz_k=helmholtz_k,
    )
    res_em = fmm.evaluate_em3d(h_current=m_cur, e_current=j_cur, e_charge=q_e)
    assert e2_ref is not None and curl_ref is not None and div_ref is not None
    assert (
        res_em.e_field is not None
        and res_em.curl_e is not None
        and res_em.div_e is not None
    )
    assert _rel_l2(res_em.e_field, e2_ref) < 20.0 * tol
    assert _rel_l2(res_em.curl_e, curl_ref) < 40.0 * tol
    assert _rel_l2(res_em.div_e, div_ref) < 20.0 * tol


def test_maxwell3d_c_vs_numpy_parity_nd() -> None:
    """Verify 3D Maxwell C99 vs NumPy fallback parity with nd=2 and complex k."""
    if not adaptive_native_c_available():
        pytest.skip("C99 compiler unavailable")
    rng = np.random.default_rng(607)
    src = _clustered_points(3, 28, seed=63)
    tgt = _clustered_points(3, 24, seed=64)
    j_cur = rng.standard_normal((2, 3, 28)) + 1j * rng.standard_normal((2, 3, 28))
    m_cur = rng.standard_normal((2, 3, 28)) + 1j * rng.standard_normal((2, 3, 28))
    q_e = rng.standard_normal((2, 28)) + 1j * rng.standard_normal((2, 28))
    k = 1.7 + 0.3j

    rc = AdaptiveMaxwell3DFMM(
        src,
        tgt,
        helmholtz_k=k,
        tol=1.0e-6,
        config=AdaptiveTreeConfig(max_leaf_size=6, backend="c"),
    ).evaluate_em3d(
        h_current=m_cur,
        e_current=j_cur,
        e_charge=q_e,
        list3_p2p_threshold=0,
        list4_p2p_threshold=0,
    )
    rn = AdaptiveMaxwell3DFMM(
        src,
        tgt,
        helmholtz_k=k,
        tol=1.0e-6,
        config=AdaptiveTreeConfig(max_leaf_size=6, backend="numpy"),
    ).evaluate_em3d(h_current=m_cur, e_current=j_cur, e_charge=q_e)
    assert rc.e_field is not None and rn.e_field is not None
    assert rc.curl_e is not None and rn.curl_e is not None
    assert rc.div_e is not None and rn.div_e is not None
    assert _rel_l2(rc.e_field, rn.e_field) < 1.0e-11
    assert _rel_l2(rc.curl_e, rn.curl_e) < 1.0e-11
    assert _rel_l2(rc.div_e, rn.div_e) < 1.0e-11


# ---------------------------------------------------------------------------
# 4. Pillar 4: 2D Stokes & 2D Biharmonic (AdaptiveStokes2DFMM / Biharmonic2D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("normalization", "same_pts"),
    [("green", False), ("raw", True), ("raw", False)],
)
def test_stokes2d_fmm_and_c_vs_numpy_parity(
    normalization: str,
    same_pts: bool,
) -> None:
    """Verify 2D Stokes FMM vel, pressure, grad, div(u)=0, and C vs NumPy."""
    rng = np.random.default_rng(707)
    n_src, n_tgt = 180, 150
    src = _clustered_points(2, n_src, seed=71)
    tgt = None if same_pts else _clustered_points(2, n_tgt, seed=72)
    forces = rng.standard_normal((2, n_src))
    doublets = rng.standard_normal((2, n_src))
    normals = rng.standard_normal((2, n_src))
    visc = 1.35

    v_ref, p_ref, g_ref = stokes2d_direct_eval(
        src,
        targets=tgt,
        forces=forces,
        doublets=doublets,
        normals=normals,
        pg=2,
        viscosity=visc,
        normalization=normalization,  # type: ignore[arg-type]
    )
    assert p_ref is not None and g_ref is not None

    cfg = AdaptiveTreeConfig(max_leaf_size=16)
    fmm = AdaptiveStokes2DFMM(
        src,
        tgt,
        tol=1.0e-9,
        viscosity=visc,
        normalization=normalization,
        config=cfg,  # type: ignore[arg-type]
    )
    res = fmm.evaluate(forces=forces, doublets=doublets, normals=normals, pg=2)
    assert res.pressure is not None and res.grad is not None

    assert _rel_l2(res.vel, v_ref) < 1.0e-8
    assert _rel_l2(res.pressure, p_ref) < 1.0e-8
    assert _rel_l2(res.grad, g_ref) < 5.0e-8

    # Incompressibility: du_x/dx + du_y/dy == 0
    div_u = res.grad[0, 0] + res.grad[1, 1]
    assert (
        np.linalg.norm(div_u) / max(1.0, float(np.linalg.norm(res.grad))) < 1.0e-10
    )

    if adaptive_native_c_available() and normalization == "raw" and same_pts:
        fmm_np = AdaptiveStokes2DFMM(
            src,
            tol=1.0e-9,
            viscosity=visc,
            normalization="raw",
            config=AdaptiveTreeConfig(max_leaf_size=16, backend="numpy"),
        )
        rn = fmm_np.evaluate(forces=forces, doublets=doublets, normals=normals, pg=2)
        assert rn.pressure is not None and rn.grad is not None
        assert _rel_l2(res.vel, rn.vel) < 1.0e-12
        assert _rel_l2(res.pressure, rn.pressure) < 1.0e-12
        assert _rel_l2(res.grad, rn.grad) < 1.0e-12


@pytest.mark.parametrize("same_pts", [True, False])
def test_biharmonic2d_scalar_and_goursat_pg3(same_pts: bool) -> None:
    """Verify 2D scalar biharmonic (r^2 log r + dipoles) and Goursat pg=3."""
    rng = np.random.default_rng(808)
    n_src, n_tgt = 180, 150
    src = _clustered_points(2, n_src, seed=81)
    tgt = None if same_pts else _clustered_points(2, n_tgt, seed=82)
    cfg = AdaptiveTreeConfig(max_leaf_size=16)
    fmm = AdaptiveBiharmonic2DFMM(src, tgt, tol=1.0e-9, config=cfg)

    # 1. Scalar r^2 log r + dipoles (pg=3)
    q = rng.standard_normal(n_src)
    dip = rng.standard_normal((2, n_src))
    p_ref, g_ref, h_ref = biharmonic2d_direct_eval(
        src, targets=tgt, charges=q, dipoles=dip, pg=3
    )
    assert g_ref is not None and h_ref is not None
    r_sc = fmm.evaluate(charges=q, dipoles=dip, pg=3)
    assert r_sc.grad is not None and r_sc.hess is not None
    assert _rel_l2(r_sc.pot, p_ref) < 1.0e-8
    assert _rel_l2(r_sc.grad, g_ref) < 1.0e-8
    assert _rel_l2(r_sc.hess, h_ref) < 5.0e-8

    # 2. Complex Goursat bhfmm2d parity + pg=3 Hessian
    c1 = rng.standard_normal(n_src) + 1j * rng.standard_normal(n_src)
    c2 = rng.standard_normal(n_src) + 1j * rng.standard_normal(n_src)
    d1 = rng.standard_normal(n_src) + 1j * rng.standard_normal(n_src)
    d2 = rng.standard_normal(n_src) + 1j * rng.standard_normal(n_src)
    d3 = rng.standard_normal(n_src) + 1j * rng.standard_normal(n_src)
    gp_ref, gg_ref, gh_ref = biharmonic2d_goursat_direct_eval(
        src, targets=tgt, charge1=c1, charge2=c2, dip1=d1, dip2=d2, dip3=d3, pg=3
    )
    assert gg_ref is not None and gh_ref is not None
    r_g = fmm.evaluate_goursat(
        charge1=c1, charge2=c2, dip1=d1, dip2=d2, dip3=d3, pg=3
    )
    assert r_g.grad is not None and r_g.hess is not None
    assert _rel_l2(r_g.pot, gp_ref) < 1.0e-8
    assert _rel_l2(r_g.grad, gg_ref) < 1.0e-8
    assert _rel_l2(r_g.hess, gh_ref) < 5.0e-8

    if adaptive_native_c_available() and same_pts:
        fmm_np = AdaptiveBiharmonic2DFMM(
            src,
            tol=1.0e-9,
            config=AdaptiveTreeConfig(max_leaf_size=16, backend="numpy"),
        )
        rn_sc = fmm_np.evaluate(charges=q, dipoles=dip, pg=3)
        rn_g = fmm_np.evaluate_goursat(
            charge1=c1, charge2=c2, dip1=d1, dip2=d2, dip3=d3, pg=3
        )
        assert rn_sc.hess is not None and rn_g.hess is not None
        assert _rel_l2(r_sc.hess, rn_sc.hess) < 1.0e-12
        assert _rel_l2(r_g.hess, rn_g.hess) < 1.0e-12


# ---------------------------------------------------------------------------
# 5. Input Validation, Layouts, and Private Cache Directory Permissions
# ---------------------------------------------------------------------------


def test_validation_layouts_and_private_cache_permissions() -> None:
    """Verify validation errors, Nxd layout support, and 0o700 cache perms."""
    rng = np.random.default_rng(909)
    pts_nx3 = rng.uniform(-1.0, 1.0, (48, 3))
    q = rng.standard_normal(48)

    r_nx3 = AdaptiveClassicalFMM(
        pts_nx3, kernel="laplace", tol=1.0e-6, layout="Nxd"
    ).evaluate(charges=q, pg=3)
    r_dxn = AdaptiveClassicalFMM(
        pts_nx3.T, kernel="laplace", tol=1.0e-6, layout="dxN"
    ).evaluate(charges=q, pg=3)
    assert r_nx3.hess is not None and r_dxn.hess is not None
    assert _rel_l2(r_nx3.hess, r_dxn.hess) < 1.0e-13

    with pytest.raises(ValueError, match="pg must be"):
        AdaptiveClassicalFMM(pts_nx3.T, kernel="laplace").evaluate(charges=q, pg=4)
    with pytest.raises(ValueError, match="viscosity"):
        AdaptiveStokes3DFMM(pts_nx3.T, viscosity=-1.0)
    with pytest.raises(ValueError, match="doublets and normals"):
        AdaptiveStokes3DFMM(pts_nx3.T).evaluate(doublets=np.ones((3, 48)))
    with pytest.raises(ValueError, match="Im\\(k\\) >= 0"):
        AdaptiveMaxwell3DFMM(pts_nx3.T, helmholtz_k=1.0 - 0.5j)
    with pytest.raises(ValueError, match="2D points"):
        AdaptiveStokes2DFMM(pts_nx3.T)
    with pytest.raises(ValueError, match="2D points"):
        AdaptiveBiharmonic2DFMM(pts_nx3.T)

    if adaptive_native_c_available():
        cdir = _classical_cache_dir()
        mode = stat.S_IMODE(cdir.stat().st_mode)
        assert mode == 0o700


# ---------------------------------------------------------------------------
# 6. Loopty Migration, Multi-Target ISL Verification, and AOT Bundle
# ---------------------------------------------------------------------------


def test_classical_zero_legacy_native_c_and_raw_loopy_tokens() -> None:
    """Verify classical FMM modules have zero legacy C99 harness or raw loopy."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "volumential" / "fmm"
    forbidden = (
        "CachedNativeLibrary",
        "compile_and_load_c99_library",
        "find_c99_compiler",
        "probe_c99_compiler",
        "ctypes.CDLL",
        "CDLL(",
        "import subprocess",
        "import loopy",
        "from loopy",
    )
    targets = [
        *sorted((root / "classical_kernels_native").glob("*.py")),
        *sorted((root / "_classical_kernels").glob("*.py")),
    ]
    assert len(targets) >= 2
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, (
                f"Forbidden token {token!r} found in {path.relative_to(root)}"
            )


def test_classical_loopty_kernels_registry_and_multitarget_isl() -> None:
    """Verify kernel registry completeness, multi-target buildable, and ISL facts."""
    from loopty.ir.kernel import Kernel as LooptyKernel

    import volumential.fmm._classical_kernels as ck

    discovered = {
        name: obj
        for name, obj in vars(ck).items()
        if isinstance(obj, LooptyKernel)
    }
    registered_objs = set(ck._CLASSICAL_KERNELS.values())
    assert set(discovered.values()) == registered_objs
    assert len(ck._CLASSICAL_KERNELS) == 34

    # Check representative kernels spanning every family across c, opencl, wasm
    # with zero duplicate C schedule builds; run full ISL facts audit across
    # one representative per family.
    sample_specs: list[tuple[str, dict[str, object], tuple[str, ...], bool]] = [
        (
            "direct_2d_laplace",
            {"has_chg": True, "has_dip": True},
            ("c", "opencl", "wasm"),
            True,
        ),
        (
            "direct_3d_real",
            {"has_chg": True, "has_dip": True},
            ("c", "opencl"),
            True,
        ),
        (
            "direct_3d_helm",
            {"has_chg": True, "has_dip": True},
            ("c", "wasm"),
            False,
        ),
        ("direct_stokes3d", {}, ("c", "opencl"), True),
        ("direct_maxwell3d", {}, ("c", "wasm"), False),
        ("direct_stokes2d", {}, ("c",), False),
        ("direct_bh2d_scalar", {"has_chg": True, "has_dip": True}, ("c",), True),
        ("direct_bh2d_goursat", {}, ("c",), False),
        (
            "list1_2d_laplace",
            {"has_chg": True, "has_dip": True},
            ("c", "opencl"),
            True,
        ),
        ("list1_stokes2d", {}, ("c",), False),
        ("fmm3d_lap_l2p_dot", {}, ("c", "opencl"), True),
        ("fmm3d_real_m2e_nd", {}, ("c", "wasm"), False),
        ("fmm3d_real_wrot_nd", {}, ("c", "wasm"), False),
        ("fmm3d_helm_m2m", {}, ("c", "opencl", "wasm"), False),
        ("fmm3d_helm_l2l", {}, ("c", "opencl", "wasm"), False),
        ("fmm3d_helm_m2e", {}, ("c", "wasm"), False),
        ("fmm2d_lap_m2l_ragged", {}, ("c", "opencl"), True),
        ("fmm2d_lap_l2p_indexed", {}, ("c", "wasm"), False),
        ("fmm2d_bessel_matvec", {}, ("c",), False),
        ("fmm2d_bessel_m2l_ragged", {}, ("c", "wasm"), False),
    ]
    for kind, kw, targets, check_facts in sample_specs:
        sc_c = None
        for tgt in targets:
            sched = ck.classical_schedule(kind, "<f8", target=tgt, **kw)
            ok, msg = sched.buildable
            assert ok, f"{kind} target={tgt} not buildable: {msg}"
            if tgt == "c":
                sc_c = sched
        if check_facts:
            assert sc_c is not None
            facts = sc_c.facts()
            refuted = [
                f for f in facts if getattr(f.status, "name", "") == "REFUTED"
            ]
            undecided = [
                f
                for f in facts
                if f.kind != "assumption"
                and getattr(f.status, "name", "") != "DECIDED"
            ]
            assert not refuted, f"{kind} has REFUTED facts: {refuted}"
            assert not undecided, f"{kind} has UNDECIDED facts: {undecided}"


def test_classical_aot_bundle_native_c_and_wasm(tmp_path) -> None:
    """Verify pure Loopty polyhedral + LIR AOT bundles build for C and WASM."""
    from pathlib import Path

    from loopty.backends.aot import AOTLibrary, build_library

    import volumential.fmm._classical_kernels as ck
    from volumential._native.builder import verify_bundle_manifest
    from volumential.fmm.classical_kernels_native import _get_classical_aot_lib

    assert ck.build_classical_external_modules("c") == ()
    assert ck.build_classical_external_modules("wasm") == ()
    ck_dir = Path(ck.__file__).resolve().parent
    assert not list(ck_dir.glob("_ext_c_*.py"))
    for py_path in ck_dir.glob("*.py"):
        src_txt = py_path.read_text(encoding="utf-8")
        assert "external-c-unverified" not in src_txt, (
            f"raw C99 tag in {py_path.name}"
        )
        assert "AOTExternalCModule" not in src_txt, (
            f"AOTExternalCModule in {py_path.name}"
        )

    if adaptive_native_c_available():
        lib = _get_classical_aot_lib()
        for sym in (
            "classical_direct_3d_lap_all_pg3_f64",
            "classical_direct_stokes3d_f64",
            "classical_direct_maxwell3d_m0_f64",
            "classical_direct_stokes2d_f64",
            "classical_direct_bh2d_scalar_f64",
            "classical_fmm3d_helm_m2m_f64",
            "classical_fmm2d_lap_m2m_f64",
            "classical_p2p_2d_yuk_f64",
            "classical_p2p_2d_helm_f64",
            "classical_bessel2d_p2m_f64",
            "classical_bessel2d_eval_f64",
            "classical_fmm3d_p2m_f64",
            "classical_fmm3d_eval_f64",
        ):
            assert hasattr(lib, sym), f"missing classical AOT symbol {sym}"

    from loopty.backends.wasm import detect_wasm_toolchain

    wasm_tc = detect_wasm_toolchain()
    wasm_flags = (
        ("-Wl,--allow-undefined",)
        if wasm_tc is not None and wasm_tc.kind in ("clang+wasm-ld", "zig")
        else ()
    )
    all_wasm = ck.build_classical_aot_kernels("wasm", dtypes=(("f64", "<f8"),))
    assert len(all_wasm) >= 40
    # Build the complete f64 WASM bundle (polyhedral + LIR special/2D/3D kernels)
    # with ZERO external_modules to prove freestanding WASM compatibility.
    wasm_dir = tmp_path / "classical_wasm"
    art = build_library(
        all_wasm,
        wasm_dir,
        name="classical_kernels_wasm",
        target="wasm",
        build_shared=False,
        external_modules=ck.build_classical_external_modules("wasm"),
        extra_flags=wasm_flags,
    )
    assert art.manifest_path.is_file()
    verify_bundle_manifest(art.manifest_path)
    assert AOTLibrary is not None
