# SPDX-License-Identifier: MIT
"""Uniform capability surface, analytical Green's laws, and enum AST ratchet.

Exercises Wave C0 (:mod:`volumential.kernels.registry`):

1. Canonical 8-family kernel registry, alias resolution, dimension/parameter
   validation, and dtype policy.
2. Exact 1D/2D/3D PDE satisfaction, scaling, symmetry, analytic continuation,
   and parity with :mod:`volumential.kernels.greens` across all 8 canonical
   families.
3. Exhaustive parametric :class:`~volumential.kernels.registry.SolverCapability`
   verification over ``(solver, kernel, dim, tree, precision)`` plus fast live
   pure-CPU solver smoke conformance across 1D/2D/3D, uniform/adaptive trees,
   and ``fp64``/``fp32``/``auto`` precisions.
4. Zero eager ``pyopencl``/``sumpy``/``loopy``/solver imports on importing
   :mod:`volumential.kernels.registry`.
5. Permanent shrinking AST ratchets forbidding any NEW private
   ``*KernelKind``/``*KernelFamily``/``*KernelType``/``*PDEKind`` ``Literal``
   enums or private ``*KernelSpec``/``*PDESpec`` classes outside
   :mod:`volumential.kernels.registry`.
"""

from __future__ import annotations

import ast
import math
import pathlib
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import volumential.kernels as kernels_pkg
from volumential.kernels.greens import (
    eval_scalar_sl_greens,
    eval_vector_sl_greens_3d,
)
from volumential.kernels.registry import (
    CANONICAL_KERNEL_NAMES,
    CANONICAL_KERNELS,
    VALID_DIMS,
    VALID_OUTPUTS,
    VALID_PRECISIONS,
    VALID_TREES,
    KernelSpec,
    SolverCapability,
    UnsupportedCapabilityError,
    capability_matrix,
    get_solver_capability,
    list_kernels,
    register_solver_capability,
    resolve_kernel,
    validate_kernel_dim,
)


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_PKG_ROOT = _REPO_ROOT / "volumential"


# ---------------------------------------------------------------------------
# Helpers for finite-difference PDE verification
# ---------------------------------------------------------------------------


def _default_test_param(name: str, dim: int) -> Any:
    """Return a representative non-trivial valid parameter for *(name, dim)*."""
    if name == "yukawa":
        return 1.7
    if name == "helmholtz":
        return 2.3
    if name == "maxwell":
        return 1.9
    if name == "anisotropic_diffusion":
        if dim == 1:
            return np.array([[2.5]])
        if dim == 2:
            return np.array([[2.2, 0.45], [0.45, 1.3]])
        return np.array([[2.4, 0.35, -0.2], [0.35, 1.5, 0.25], [-0.2, 0.25, 1.1]])
    if name == "stokes":
        return 1.3
    if name == "elasticity":
        return (1.4, 0.27)
    return None


def _test_point(dim: int) -> np.ndarray:
    """Return an asymmetric off-origin test displacement in *dim* dimensions."""
    coords = np.array([0.73, -0.51, 0.62], dtype=np.float64)
    return coords[:dim].copy()


def _fd_grad(fn: Any, x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """4th-order central finite-difference gradient along the leading axis."""
    dim = x.shape[0]
    out = []
    for axis in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[axis] = h
        deriv = (
            -fn(x + 2.0 * e)
            + 8.0 * fn(x + e)
            - 8.0 * fn(x - e)
            + fn(x - 2.0 * e)
        ) / (12.0 * h)
        out.append(deriv)
    return np.stack(out, axis=0)


def _fd_hessian(fn: Any, x: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """4th-order central finite-difference Hessian matrix on axes ``(0, 1)``."""
    dim = x.shape[0]
    f0 = fn(x)
    sample = np.asarray(f0)
    hess = np.zeros((dim, dim, *sample.shape), dtype=sample.dtype)
    for i in range(dim):
        ei = np.zeros(dim, dtype=np.float64)
        ei[i] = h
        hess[i, i] = (
            -fn(x + 2.0 * ei)
            + 16.0 * fn(x + ei)
            - 30.0 * f0
            + 16.0 * fn(x - ei)
            - fn(x - 2.0 * ei)
        ) / (12.0 * h * h)
        for j in range(i + 1, dim):
            ej = np.zeros(dim, dtype=np.float64)
            ej[j] = h
            d_ij = (
                fn(x + ei + ej)
                - fn(x + ei - ej)
                - fn(x - ei + ej)
                + fn(x - ei - ej)
            ) / (4.0 * h * h)
            d_ij_2h = (
                fn(x + 2.0 * ei + 2.0 * ej)
                - fn(x + 2.0 * ei - 2.0 * ej)
                - fn(x - 2.0 * ei + 2.0 * ej)
                + fn(x - 2.0 * ei - 2.0 * ej)
            ) / (16.0 * h * h)
            # Richardson extrapolation upgrades 2nd-order mixed FD to 4th order.
            mixed = (4.0 * d_ij - d_ij_2h) / 3.0
            hess[i, j] = mixed
            hess[j, i] = mixed
    return hess


def _fd_laplacian(fn: Any, x: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """4th-order central finite-difference Laplacian at *x*."""
    dim = x.shape[0]
    f0 = fn(x)
    total = np.zeros_like(f0)
    for i in range(dim):
        ei = np.zeros(dim, dtype=np.float64)
        ei[i] = h
        total = total + (
            -fn(x + 2.0 * ei)
            + 16.0 * fn(x + ei)
            - 30.0 * f0
            + 16.0 * fn(x - ei)
            - fn(x - 2.0 * ei)
        ) / (12.0 * h * h)
    return total


# ---------------------------------------------------------------------------
# 1. Registry metadata, aliases, validation, and dtype policy
# ---------------------------------------------------------------------------


def test_canonical_registry_structure_and_reexports() -> None:
    """Verify the 8 canonical kernels, immutability, and package re-exports."""
    expected = (
        "laplace",
        "yukawa",
        "helmholtz",
        "biharmonic",
        "anisotropic_diffusion",
        "stokes",
        "elasticity",
        "maxwell",
    )
    assert expected == CANONICAL_KERNEL_NAMES
    assert tuple(CANONICAL_KERNELS.keys()) == expected
    assert all(isinstance(s, KernelSpec) for s in CANONICAL_KERNELS.values())
    assert {"auto", "fp64", "fp32", "fp16", "fp16_mixed", "mixed"} == (
        VALID_PRECISIONS
    )
    assert kernels_pkg.CANONICAL_KERNELS is CANONICAL_KERNELS
    assert kernels_pkg.resolve_kernel is resolve_kernel
    assert kernels_pkg.SolverCapability is SolverCapability
    assert issubclass(UnsupportedCapabilityError, ValueError)

    with pytest.raises(TypeError):
        CANONICAL_KERNELS["custom"] = CANONICAL_KERNELS[  # type: ignore[index]
            "laplace"
        ]

    assert [s.name for s in list_kernels(dim=1)] == [
        "laplace",
        "yukawa",
        "helmholtz",
        "biharmonic",
        "anisotropic_diffusion",
    ]
    assert [s.name for s in list_kernels(dim=2)] == [
        "laplace",
        "yukawa",
        "helmholtz",
        "biharmonic",
        "anisotropic_diffusion",
        "stokes",
        "elasticity",
    ]
    assert [s.name for s in list_kernels(dim=3)] == list(expected)
    assert [s.name for s in list_kernels(is_vector=True)] == [
        "stokes",
        "elasticity",
        "maxwell",
    ]
    assert [s.name for s in list_kernels(is_vector=False)] == [
        "laplace",
        "yukawa",
        "helmholtz",
        "biharmonic",
        "anisotropic_diffusion",
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("laplace", "laplace"),
        ("Laplace", "laplace"),
        ("poisson", "laplace"),
        ("modified-helmholtz", "yukawa"),
        ("Screened Poisson", "yukawa"),
        ("acoustic", "helmholtz"),
        ("bilaplacian", "biharmonic"),
        ("anisotropic", "anisotropic_diffusion"),
        ("Anisotropic-Laplace", "anisotropic_diffusion"),
        ("stokeslet", "stokes"),
        ("stresslet", "stokes"),
        ("navier_elasticity", "elasticity"),
        ("Kelvinlet", "elasticity"),
        ("maxwell-dyadic", "maxwell"),
    ],
)
def test_resolve_kernel_aliases(raw: str, expected: str) -> None:
    """All canonical names and aliases normalize deterministically."""
    spec = resolve_kernel(raw)
    assert spec.name == expected
    assert resolve_kernel(spec) is spec


def test_component_count_dtype_and_validation_errors() -> None:
    """Verify component counts, default dtypes, and strict error reporting."""
    assert CANONICAL_KERNELS["laplace"].component_count(1) == 1
    assert CANONICAL_KERNELS["stokes"].component_count(2) == 2
    assert CANONICAL_KERNELS["stokes"].component_count(3) == 3
    assert CANONICAL_KERNELS["elasticity"].component_count(2) == 2
    assert CANONICAL_KERNELS["maxwell"].component_count(3) == 3

    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        CANONICAL_KERNELS["maxwell"].component_count(2)
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.axis == "dim"

    assert CANONICAL_KERNELS["laplace"].default_dtype(precision="fp64") == np.float64
    assert CANONICAL_KERNELS["laplace"].default_dtype(precision="fp32") == np.float32
    assert CANONICAL_KERNELS["laplace"].default_dtype(precision="auto") == np.float64
    assert (
        CANONICAL_KERNELS["helmholtz"].default_dtype(2.0, precision="fp64")
        == np.complex128
    )
    assert (
        CANONICAL_KERNELS["helmholtz"].default_dtype(2.0, precision="fp32")
        == np.complex64
    )
    assert (
        CANONICAL_KERNELS["maxwell"].default_dtype(1.5, precision="fp64")
        == np.complex128
    )

    with pytest.raises(UnsupportedCapabilityError):
        CANONICAL_KERNELS["yukawa"].default_dtype(1.0 + 1.0j)
    with pytest.raises(UnsupportedCapabilityError):
        CANONICAL_KERNELS["laplace"].default_dtype(precision="bf16")

    # Validation checks across invalid kernels, dims, and parameters.
    with pytest.raises(UnsupportedCapabilityError):
        resolve_kernel("nonexistent_kernel")
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim("stokes", 1)
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim("elasticity", 1)
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim("maxwell", 2, param=1.0)
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim("laplace", True)  # type: ignore[arg-type]
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim("yukawa", 3, param=None)
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim("yukawa", 3, param=-1.0)
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim("helmholtz", 2, param=1.0 - 0.5j)
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim("laplace", 3, param=2.0)
    # Zero default parameter is accepted on parameter-free kernels.
    assert validate_kernel_dim("laplace", 3, param=0.0).name == "laplace"
    # Indefinite or non-symmetric diffusion tensor is rejected.
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim(
            "anisotropic_diffusion", 2, param=np.array([[1.0, 2.0], [2.0, 1.0]])
        )
    with pytest.raises(UnsupportedCapabilityError):
        validate_kernel_dim("elasticity", 3, param=0.5)


# ---------------------------------------------------------------------------
# 2. Exact 1D/2D/3D PDE, symmetry, scaling, and analytic continuation laws
# ---------------------------------------------------------------------------


_ALL_KERNEL_DIM_PAIRS: list[tuple[str, int]] = [
    (name, dim)
    for name in CANONICAL_KERNEL_NAMES
    for dim in CANONICAL_KERNELS[name].valid_dims
]


@pytest.mark.parametrize(("name", "dim"), _ALL_KERNEL_DIM_PAIRS)
def test_fundamental_solution_symmetry_zero_guard_and_pde(
    name: str, dim: int
) -> None:
    """Every canonical (kernel, dim) obeys symmetry, zero-guard, and its PDE."""
    spec = CANONICAL_KERNELS[name]
    param = _default_test_param(name, dim)
    x = _test_point(dim)

    g_pos = spec.fundamental_solution_numpy(x, dim=dim, param=param)
    g_neg = spec.fundamental_solution_numpy(-x, dim=dim, param=param)
    g_zero = spec.fundamental_solution_numpy(
        np.zeros((2, dim), dtype=np.float64), dim=dim, param=param
    )

    expected_shape = (dim, dim) if spec.is_vector else ()
    assert g_pos.shape == expected_shape
    assert np.all(np.isfinite(g_pos))
    assert np.all(np.isfinite(g_zero))
    # Even parity G(-r) = G(r) for all 8 fundamental solutions.
    np.testing.assert_allclose(g_pos, g_neg, rtol=1e-13, atol=1e-14)
    if spec.is_vector:
        np.testing.assert_allclose(
            g_pos, np.swapaxes(g_pos, -1, -2), rtol=1e-13, atol=1e-14
        )

    def eval_pt(pt: np.ndarray) -> np.ndarray:
        return spec.fundamental_solution_numpy(pt, dim=dim, param=param)

    if name == "laplace":
        lap = _fd_laplacian(eval_pt, x)
        assert abs(lap) < 1e-9

    elif name == "yukawa":
        kap = float(param)
        res = -_fd_laplacian(eval_pt, x) + (kap * kap) * g_pos
        assert abs(res) < 1e-9 * max(abs(g_pos), 1.0)

    elif name == "helmholtz":
        k_val = complex(param)
        res = -_fd_laplacian(eval_pt, x) - (k_val * k_val) * g_pos
        assert abs(res) < 1e-9 * max(abs(g_pos), 1.0)

    elif name == "biharmonic":
        neg_lap = -_fd_laplacian(eval_pt, x)
        g_lap = CANONICAL_KERNELS["laplace"].fundamental_solution_numpy(x, dim=dim)
        if dim in (1, 3):
            np.testing.assert_allclose(neg_lap, g_lap, rtol=1e-8, atol=1e-9)
        else:
            # In 2D, -Delta(r^2 log r / 8pi) = -(log r + 1) / (2pi) = G_lap - 1/(2pi)
            np.testing.assert_allclose(
                neg_lap, g_lap - 1.0 / (2.0 * math.pi), rtol=1e-8, atol=1e-9
            )
        # Delta^2 G = 0 away from the origin.
        bilap = _fd_laplacian(lambda p: _fd_laplacian(eval_pt, p, h=1e-2), x, h=1e-2)
        assert abs(bilap) < 1e-6

    elif name == "anisotropic_diffusion":
        a_mat = np.asarray(param, dtype=np.float64)
        hess = _fd_hessian(eval_pt, x)
        div_a_grad = float(np.sum(a_mat * hess))
        assert abs(div_a_grad) < 1e-9

    elif name == "stokes":
        mu = float(param)
        grad_g = _fd_grad(eval_pt, x)  # shape (dim_d, i, j)
        div_g = np.einsum("iij->j", grad_g)
        np.testing.assert_allclose(div_g, 0.0, atol=1e-9)

        def pressure(pt: np.ndarray) -> np.ndarray:
            r2 = float(np.dot(pt, pt))
            if dim == 2:
                return pt / (2.0 * math.pi * r2)
            return pt / (4.0 * math.pi * r2 * math.sqrt(r2))

        grad_p = _fd_grad(pressure, x)  # shape (i, j)
        lap_g = _fd_laplacian(eval_pt, x)  # shape (i, j)
        np.testing.assert_allclose(-mu * lap_g + grad_p, 0.0, atol=1e-8)

    elif name == "elasticity":
        mu, nu = param
        hess_g = _fd_hessian(eval_pt, x)  # shape (a, b, i, j)
        lap_g = np.einsum("aaij->ij", hess_g)
        grad_div_g = np.einsum("ikkl->il", hess_g)
        res = -mu * lap_g - (mu / (1.0 - 2.0 * nu)) * grad_div_g
        np.testing.assert_allclose(res, 0.0, atol=1e-8)

    elif name == "maxwell":
        k_val = complex(param)
        grad_g = _fd_grad(eval_pt, x)  # shape (a, i, j)
        div_g = np.einsum("iij->j", grad_g)
        np.testing.assert_allclose(div_g, 0.0, atol=1e-8)
        lap_g = _fd_laplacian(eval_pt, x)
        np.testing.assert_allclose(-lap_g - (k_val * k_val) * g_pos, 0.0, atol=1e-8)
        # Exact trace identity: tr(G) = 2 g_k(r).
        g_helm = CANONICAL_KERNELS["helmholtz"].fundamental_solution_numpy(
            x, dim=3, param=k_val
        )
        np.testing.assert_allclose(np.trace(g_pos), 2.0 * g_helm, rtol=1e-13)


def test_analytic_continuation_scaling_limits_and_greens_parity() -> None:
    """Verify Helmholtz->Yukawa continuation, scaling laws, and greens.py parity."""
    # 1. Helmholtz(k = i * kappa) == Yukawa(kappa) in 1D, 2D, and 3D.
    kappa = 1.65
    for dim in VALID_DIMS:
        pts = np.stack([_test_point(dim), 1.4 * _test_point(dim)], axis=0)
        g_yuk = CANONICAL_KERNELS["yukawa"].fundamental_solution_numpy(
            pts, dim=dim, param=kappa
        )
        g_hlm = CANONICAL_KERNELS["helmholtz"].fundamental_solution_numpy(
            pts, dim=dim, param=1j * kappa
        )
        np.testing.assert_allclose(g_hlm.real, g_yuk, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(g_hlm.imag, 0.0, atol=1e-14)

    # 2. Homogeneous scaling laws.
    alpha = 2.7
    x1 = _test_point(1)
    x2 = _test_point(2)
    x3 = _test_point(3)
    lap = CANONICAL_KERNELS["laplace"]
    np.testing.assert_allclose(
        lap.fundamental_solution_numpy(alpha * x1, dim=1),
        alpha * lap.fundamental_solution_numpy(x1, dim=1),
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        lap.fundamental_solution_numpy(alpha * x2, dim=2),
        lap.fundamental_solution_numpy(x2, dim=2) - math.log(alpha) / (2 * math.pi),
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        lap.fundamental_solution_numpy(alpha * x3, dim=3),
        lap.fundamental_solution_numpy(x3, dim=3) / alpha,
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        CANONICAL_KERNELS["stokes"].fundamental_solution_numpy(alpha * x3, dim=3),
        CANONICAL_KERNELS["stokes"].fundamental_solution_numpy(x3, dim=3) / alpha,
        rtol=1e-14,
    )

    # 3. Elasticity -> Stokes incompressible limit as nu -> 0.5^- (2D & 3D).
    for dim in (2, 3):
        x = _test_point(dim)
        g_stokes = CANONICAL_KERNELS["stokes"].fundamental_solution_numpy(
            x, dim=dim, param=1.2
        )
        g_elas = CANONICAL_KERNELS["elasticity"].fundamental_solution_numpy(
            x, dim=dim, param=(1.2, 0.5 - 1e-8)
        )
        np.testing.assert_allclose(g_elas, g_stokes, rtol=1e-6, atol=1e-7)

    # 4. Exact parity with volumential.kernels.greens (2D/3D scalar & 3D vector).
    for dim in (2, 3):
        pts = np.stack([_test_point(dim), -0.8 * _test_point(dim)], axis=0)
        for fam, prm in (("laplace", 0.0), ("yukawa", 1.9), ("helmholtz", 2.4)):
            g_reg = CANONICAL_KERNELS[fam].fundamental_solution_numpy(
                pts, dim=dim, param=None if fam == "laplace" else prm
            )
            g_ref = eval_scalar_sl_greens(pts, dim=dim, family=fam, param=prm)
            np.testing.assert_allclose(g_reg, g_ref, rtol=1e-14, atol=1e-15)

    pts3 = np.stack([x3, -1.2 * x3], axis=0)
    np.testing.assert_allclose(
        CANONICAL_KERNELS["stokes"].fundamental_solution_numpy(
            pts3, dim=3, param=1.5
        ),
        eval_vector_sl_greens_3d(pts3, family="stokes", mu=1.5),
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        CANONICAL_KERNELS["elasticity"].fundamental_solution_numpy(
            pts3, dim=3, param=(1.5, 0.28)
        ),
        eval_vector_sl_greens_3d(
            pts3, family="navier_elasticity", mu=1.5, nu=0.28
        ),
        rtol=1e-14,
    )


# ---------------------------------------------------------------------------
# 3. Exhaustive SolverCapability matrix verification
# ---------------------------------------------------------------------------


_EXPECTED_CORE_SOLVERS: tuple[str, ...] = (
    "adaptive_native_fmm",
    "box_dmk",
    "cutcell_local_fit",
    "fast_native_fmm",
    "fast_volume_pareto",
    "octree_bie_multigrid",
    "pde_conforming",
    "tables_duffy",
    "tables_identity",
    "tables_windowed_rke",
    "unified_boxcode",
)


def test_capability_matrix_exhaustive_require_and_registration() -> None:
    """Verify every cell of (solver, kernel, dim, tree, precision, output)."""
    mat = capability_matrix()
    for solver_name in _EXPECTED_CORE_SOLVERS:
        assert solver_name in mat
        assert get_solver_capability(solver_name) == mat[solver_name]

    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        get_solver_capability("unknown_solver_xyz")
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.axis == "solver"

    checked_cells = 0
    for cap in mat.values():
        supported_set = set(cap.supported_cells())
        for k_name in CANONICAL_KERNEL_NAMES:
            spec = CANONICAL_KERNELS[k_name]
            for dim in VALID_DIMS:
                prm = (
                    _default_test_param(k_name, dim)
                    if dim in spec.valid_dims
                    else None
                )
                for tree in sorted(VALID_TREES):
                    for prec in ("auto", "fp64", "fp32", "fp16_mixed"):
                        expected_ok = (k_name, dim, tree, prec) in supported_set
                        assert (
                            cap.supports(
                                k_name, dim, tree=tree, precision=prec, param=prm
                            )
                            is expected_ok
                        )
                        if expected_ok:
                            resolved = cap.require(
                                k_name, dim, tree=tree, precision=prec, param=prm
                            )
                            assert resolved is spec
                        else:
                            with pytest.raises(UnsupportedCapabilityError) as err:
                                cap.require(
                                    k_name, dim, tree=tree, precision=prec, param=prm
                                )
                            assert isinstance(err.value, ValueError)
                            assert err.value.axis is not None
                        checked_cells += 1
        # Verify output axis checks on at least one valid cell.
        k0, d0, t0, p0 = cap.supported_cells()[0]
        prm0 = _default_test_param(k0, d0)
        for out in sorted(VALID_OUTPUTS):
            if out in cap.outputs:
                cap.require(k0, d0, tree=t0, precision=p0, output=out, param=prm0)
            else:
                with pytest.raises(UnsupportedCapabilityError) as err:
                    cap.require(
                        k0, d0, tree=t0, precision=p0, output=out, param=prm0
                    )
                assert err.value.axis == "output"

    assert checked_cells == len(mat) * len(CANONICAL_KERNEL_NAMES) * 3 * 2 * 4

    # Test registration guards (duplicate rejection & mismatch).
    with pytest.raises(ValueError, match="already registered"):
        register_solver_capability("box_dmk", mat["box_dmk"])
    with pytest.raises(ValueError, match="does not match"):
        register_solver_capability("wrong_key", mat["box_dmk"])


# ---------------------------------------------------------------------------
# 4. Fast live pure-CPU solver smoke conformance checks (1D/2D/3D)
# ---------------------------------------------------------------------------


def _direct_potential_from_registry(
    pts: np.ndarray,
    weights: np.ndarray,
    *,
    kernel: str,
    dim: int,
    param: Any = None,
) -> np.ndarray:
    """Evaluate exact direct point-source sum using :class:`KernelSpec`."""
    diff = pts[:, None, :] - pts[None, :, :]
    spec = resolve_kernel(kernel)
    g_mat = spec.fundamental_solution_numpy(diff, dim=dim, param=param)
    np.fill_diagonal(g_mat, 0.0)
    return g_mat @ weights


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("kernel", ["laplace", "yukawa", "helmholtz"])
def test_live_conformance_unified_boxcode_1d_2d_3d(dim: int, kernel: str) -> None:
    """Live pure-CPU conformance of ``unified_boxcode`` across 1D/2D/3D kernels."""
    from volumential.fmm.unified_boxcode import make_unified_boxcode_solver

    cap = get_solver_capability("unified_boxcode")
    param = None if kernel == "laplace" else (1.5 if kernel == "yukawa" else 1.8)
    cap.require(kernel, dim, tree="uniform", precision="fp64", param=param)

    rng = np.random.default_rng(100 + 10 * dim)
    n_pts = 48 if dim < 3 else 36
    pts = rng.uniform(-0.8, 0.8, size=(n_pts, dim))
    weights = rng.standard_normal(n_pts)

    solver = make_unified_boxcode_solver(
        None,
        dim=dim,
        tol=1e-5,
        kernel_type=kernel,
        kappa=float(param) if kernel == "yukawa" else 0.0,
        helmholtz_k=float(param) if kernel == "helmholtz" else 0.0,
        level=1,
        list1_mode="direct_p2p",
        backend="loopty-c",
    )
    res = solver.solve_points(pts, weights)
    ref = _direct_potential_from_registry(
        pts, weights, kernel=kernel, dim=dim, param=param
    )
    rel_err = float(
        np.linalg.norm(res.potential - ref) / max(float(np.linalg.norm(ref)), 1e-30)
    )
    assert np.all(np.isfinite(res.potential))
    assert rel_err < 1e-5


@pytest.mark.parametrize(
    ("dim", "kernel"),
    [
        (2, "laplace"),
        (2, "yukawa"),
        (2, "helmholtz"),
        (3, "laplace"),
        (3, "yukawa"),
        (3, "helmholtz"),
    ],
)
@pytest.mark.parametrize("precision", ["fp64", "fp32", "auto"])
def test_live_conformance_adaptive_native_fmm(
    dim: int, kernel: str, precision: str
) -> None:
    """Live pure-CPU conformance of ``adaptive_native_fmm`` across precision/dim."""
    from volumential.fmm.adaptive_native_fmm import adaptive_fmm_eval
    from volumential.tree import AdaptiveTreeConfig

    cap = get_solver_capability("adaptive_native_fmm")
    param = None if kernel == "laplace" else (1.4 if kernel == "yukawa" else 1.6)
    cap.require(kernel, dim, tree="adaptive", precision=precision, param=param)

    rng = np.random.default_rng(2026 + dim)
    n_pts = 96
    pts_nx = rng.uniform(-0.9, 0.9, size=(n_pts, dim))
    charges = rng.standard_normal(n_pts)
    tol = 1e-4 if precision == "fp32" else 1e-6

    res = adaptive_fmm_eval(
        pts_nx.T,
        charges=charges,
        kernel=kernel,
        kappa=float(param) if kernel == "yukawa" else 0.0,
        helmholtz_k=complex(param) if kernel == "helmholtz" else 0.0j,
        tol=tol,
        normalization="green",
        config=AdaptiveTreeConfig(max_leaf_size=16, backend="numpy"),
    )
    ref = _direct_potential_from_registry(
        pts_nx, charges, kernel=kernel, dim=dim, param=param
    )
    rel_err = float(
        np.linalg.norm(res.pot - ref) / max(float(np.linalg.norm(ref)), 1e-30)
    )
    assert np.all(np.isfinite(res.pot))
    assert rel_err < 1e-3


def test_live_conformance_adaptive_native_fmm_helmholtz_3d_parity() -> None:
    """Verify 3D Helmholtz in ``adaptive_native_fmm`` matches registry."""
    from volumential.fmm.adaptive_native_fmm import adaptive_fmm_eval

    cap = get_solver_capability("adaptive_native_fmm")
    assert cap.supports("helmholtz", 3, param=1.5)
    pts_nx = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float64)
    charges = np.ones(2, dtype=np.float64)
    res = adaptive_fmm_eval(
        pts_nx.T,
        charges=charges,
        kernel="helmholtz",
        helmholtz_k=1.5,
        normalization="green",
    )
    ref = _direct_potential_from_registry(
        pts_nx, charges, kernel="helmholtz", dim=3, param=1.5
    )
    np.testing.assert_allclose(res.pot, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kernel", ["laplace", "yukawa"])
@pytest.mark.parametrize("precision", ["fp64", "fp32", "auto"])
def test_live_conformance_fast_native_fmm_3d(kernel: str, precision: str) -> None:
    """Live pure-CPU conformance of 3D ``fast_native_fmm`` across precisions."""
    from volumential.fmm.fast_native_fmm import fast_native_point_fmm

    cap = get_solver_capability("fast_native_fmm")
    param = None if kernel == "laplace" else 1.5
    cap.require(kernel, 3, tree="uniform", precision=precision, param=param)

    rng = np.random.default_rng(3030)
    pts = rng.uniform(-0.8, 0.8, size=(64, 3))
    charges = rng.standard_normal(64)
    tol = 1e-4 if precision == "fp32" else 1e-6
    pot = fast_native_point_fmm(
        pts,
        charges,
        kernel=kernel,
        kappa=0.0 if param is None else float(param),
        tol=tol,
        precision=precision,
        normalization="green",
    )
    ref = _direct_potential_from_registry(
        pts, charges, kernel=kernel, dim=3, param=param
    )
    rel_err = float(
        np.linalg.norm(pot - ref) / max(float(np.linalg.norm(ref)), 1e-30)
    )
    assert np.all(np.isfinite(pot))
    assert rel_err < 5e-3


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_live_conformance_tables_duffy_1d_2d_3d(dim: int) -> None:
    """Live pure-CPU conformance of ``tables_duffy`` with registry Green's func."""
    from volumential.tables.duffy import box_quad_duffy_radial_nd

    cap = get_solver_capability("tables_duffy")
    spec = cap.require("laplace", dim, tree="uniform", precision="fp64")

    center = np.full(dim, 0.5, dtype=np.float64)

    def integrand(*coords: Any) -> Any:
        stacked = np.stack(
            [np.asarray(c, dtype=np.float64) for c in coords], axis=-1
        )
        return spec.fundamental_solution_numpy(stacked - center, dim=dim)

    val, _ = box_quad_duffy_radial_nd(
        integrand,
        bounds=[(0.0, 1.0)] * dim,
        singular_point=tuple(center),
        deg_regular=4,
        radial_quad_order=21,
    )
    assert np.isfinite(val)
    if dim == 1:
        # Exact integral of -0.5 * |x - 0.5| over [0, 1] is -1/8.
        np.testing.assert_allclose(val, -0.125, rtol=1e-12)
    elif dim == 2:
        # -1/(2pi) * int_{[-0.5,0.5]^2} log(r) > 0 since r <= 1/sqrt(2) < 1.
        assert val > 0.0
    else:
        assert val > 0.0


def test_live_conformance_octree_bie_multigrid_refusal_parity() -> None:
    """``octree_bie_multigrid`` 2D/3D capabilities match live kernels."""
    from volumential.fmm.octree_bie_multigrid import (
        MultigridKernelSpec,
        eval_multigrid_sl_kernel,
        eval_multigrid_vec_sl_kernel,
    )

    cap = get_solver_capability("octree_bie_multigrid")
    # 2D Stokes, elasticity, and anisotropic diffusion are supported (Wave G4).
    x2 = np.array([[0.3, -0.4]], dtype=np.float64)
    y2 = np.array([[-0.2, 0.1]], dtype=np.float64)
    for fam_reg in ("stokes", "elasticity", "anisotropic_diffusion"):
        assert cap.supports(fam_reg, 2)
        cap.require(fam_reg, 2, tree="adaptive", precision="fp64")
        mg_fam = "navier_elasticity" if fam_reg == "elasticity" else fam_reg
        spec2 = MultigridKernelSpec(family=mg_fam, dim=2)  # type: ignore[arg-type]
        if fam_reg == "anisotropic_diffusion":
            g2_mg = eval_multigrid_sl_kernel(x2, y2, spec2)[0, 0]
            a_inv = spec2.resolved_aniso_pde.metric_inv
            assert a_inv is not None
            a_mat = np.linalg.inv(a_inv)
            g2_reg = CANONICAL_KERNELS[fam_reg].fundamental_solution_numpy(
                x2[0] - y2[0], dim=2, param=a_mat
            )
            np.testing.assert_allclose(g2_mg, g2_reg, rtol=1e-14)
        else:
            g2_mg = eval_multigrid_vec_sl_kernel(x2, y2, spec2)[0, 0]
            p_reg = (
                spec2.viscosity
                if fam_reg == "stokes"
                else (spec2.shear_modulus, spec2.poisson_ratio)
            )
            g2_reg = CANONICAL_KERNELS[fam_reg].fundamental_solution_numpy(
                x2[0] - y2[0], dim=2, param=p_reg
            )
            np.testing.assert_allclose(g2_mg, g2_reg, rtol=1e-14)

    # Supported 3D Laplace matches registry fundamental solution identically.
    cap.require("laplace", 3, tree="adaptive", precision="fp64")
    x = np.array([[0.3, -0.4, 0.5]], dtype=np.float64)
    y = np.array([[-0.2, 0.1, -0.3]], dtype=np.float64)
    g_mg = eval_multigrid_sl_kernel(
        x, y, MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    )[0, 0]
    g_reg = CANONICAL_KERNELS["laplace"].fundamental_solution_numpy(
        x[0] - y[0], dim=3
    )
    np.testing.assert_allclose(g_mg, g_reg, rtol=1e-14)


# ---------------------------------------------------------------------------
# 5. Zero eager heavy/optional imports gate
# ---------------------------------------------------------------------------


def test_registry_import_has_zero_eager_optional_or_solver_imports() -> None:
    """Importing ``volumential.kernels.registry`` loads no optional/solver stack."""
    blocked = (
        "pyopencl",
        "sumpy",
        "loopy",
        "boxtree",
        "meshmode",
        "arraycontext",
        "pytential",
        "gmsh_interop",
        "pyfmmlib",
    )
    script = f"""
import sys

for mod in {blocked!r}:
    sys.modules[mod] = None

import volumential.kernels.registry as reg
import volumential.kernels as knl

assert reg.CANONICAL_KERNELS is knl.CANONICAL_KERNELS
assert len(reg.CANONICAL_KERNELS) == 8
assert len(reg.capability_matrix()) >= 11

# Verify no higher-layer solver or optional packages were eagerly loaded.
forbidden_loaded = [
    m for m, mod_obj in sys.modules.items()
    if mod_obj is not None and (
        m in {blocked!r}
        or m.startswith((
            "volumential.fmm",
            "volumential.dmk",
            "volumential.tables",
            "volumential.mesh",
            "volumential.source",
            "volumential.extensions",
        ))
    )
]
assert not forbidden_loaded, f"Unexpected eager imports: {{forbidden_loaded}}"

# Exercise pure-CPU registry evaluation across all 8 canonical families.
import numpy as np
x3 = np.array([0.5, -0.4, 0.3], dtype=np.float64)
for name, spec in reg.CANONICAL_KERNELS.items():
    prm = 1.5 if spec.requires_positive_param else None
    val = spec.fundamental_solution_numpy(x3, dim=3, param=prm)
    assert np.all(np.isfinite(val)), f"Non-finite output for {{name}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Isolated registry import failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# 6. Permanent Shrinking AST Ratchet: Ban New Private Kernel Enums & Specs
# ---------------------------------------------------------------------------

_PRIVATE_ENUM_NAME_RE = re.compile(r"(?:Kernel(?:Kind|Family|Type)|PDEKind)$")
_PRIVATE_SPEC_CLASS_RE = re.compile(r"(?:KernelSpec|PDESpec)$")
_PRIVATE_DEF_PREFILTER_RE = re.compile(
    r"(?:Kernel(?:Kind|Family|Type|Spec)|PDE(?:Kind|Spec))\b"
)

# Frozen shrinking allowlist of pre-existing private Literal kernel enums
# outside ``volumential/kernels/registry.py``. Consolidation waves (C1-C9) may
# ONLY shrink this set toward empty; adding ANY new site fails CI immediately.
_ALLOWED_PRIVATE_KERNEL_ENUM_SITES: frozenset[tuple[str, str]] = frozenset(
    {
        ("fmm/distributed_mpi/_comm.py", "DistributedKernelType"),
        ("fmm/engine_selection.py", "KernelFamily"),
        ("fmm/list1_factored_table/_types.py", "KernelKind"),
        ("fmm/octree_bie_multigrid/types.py", "MGKernelFamily"),
        ("fmm/unified_boxcode/local_ball_layer/meshes.py", "LayerKernelKind"),
        ("fmm/unified_boxcode/windows.py", "KernelKind"),
    }
)

# Frozen shrinking allowlist of pre-existing private *KernelSpec / *PDESpec
# classes outside ``volumential/kernels/registry.py``.
_ALLOWED_PRIVATE_KERNEL_SPEC_CLASSES: frozenset[tuple[str, str]] = frozenset(
    {
        ("fmm/compressed_bbq/kernels.py", "BBQKernelSpec"),
        ("fmm/nonclassical_pde_fmm/_specs.py", "NonClassicalPDESpec"),
        ("fmm/octree_bie_multigrid/types.py", "MultigridKernelSpec"),
        ("fmm/universal_target_specific/_specs.py", "UniversalPDESpec"),
        ("tables/cache/_types.py", "KernelSpec"),
    }
)


def _rhs_uses_literal(node: ast.AST) -> bool:
    """Return ``True`` if AST *node* references ``Literal``."""
    return any(
        (isinstance(sub, ast.Name) and sub.id == "Literal")
        or (isinstance(sub, ast.Attribute) and sub.attr == "Literal")
        for sub in ast.walk(node)
    )


def _scan_module_for_private_kernel_defs(
    src: str, filename: str
) -> tuple[set[str], set[str]]:
    """Return ``(enum_names, spec_class_names)`` defined in *src*."""
    tree = ast.parse(src, filename=filename)
    enums: set[str] = set()
    specs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _rhs_uses_literal(node.value):
            for target in node.targets:
                if isinstance(target, ast.Name) and _PRIVATE_ENUM_NAME_RE.search(
                    target.id
                ):
                    enums.add(target.id)
        elif (
            isinstance(node, ast.AnnAssign)
            and node.value is not None
            and _rhs_uses_literal(node.value)
            and isinstance(node.target, ast.Name)
            and _PRIVATE_ENUM_NAME_RE.search(node.target.id)
        ):
            enums.add(node.target.id)
        elif (
            isinstance(node, ast.TypeAlias)
            and _rhs_uses_literal(node.value)
            and _PRIVATE_ENUM_NAME_RE.search(node.name.id)
        ):
            enums.add(node.name.id)
        elif isinstance(node, ast.ClassDef):
            if _PRIVATE_ENUM_NAME_RE.search(node.name):
                enums.add(node.name)
            if _PRIVATE_SPEC_CLASS_RE.search(node.name):
                specs.add(node.name)
    return enums, specs


def test_no_new_private_kernel_enums_or_specs_repo_wide() -> None:
    """Permanent AST ratchet banning new private kernel enums/specs."""
    found_enums: set[tuple[str, str]] = set()
    found_specs: set[tuple[str, str]] = set()

    for py_path in sorted(_PKG_ROOT.rglob("*.py")):
        rel = py_path.relative_to(_PKG_ROOT).as_posix()
        if rel == "kernels/registry.py":
            continue
        src = py_path.read_text(encoding="utf-8")
        if not _PRIVATE_DEF_PREFILTER_RE.search(src):
            continue
        enums, specs = _scan_module_for_private_kernel_defs(src, rel)
        for name in enums:
            found_enums.add((rel, name))
        for name in specs:
            found_specs.add((rel, name))

    new_enums = sorted(found_enums - _ALLOWED_PRIVATE_KERNEL_ENUM_SITES)
    assert not new_enums, (
        "New private *KernelKind/*KernelFamily/*KernelType/*PDEKind enum(s) "
        "detected outside volumential/kernels/registry.py. Import canonical "
        "KernelSpec / resolve_kernel from volumential.kernels.registry instead:\n"
        + "\n".join(f"  - {rel}:{name}" for rel, name in new_enums)
    )

    new_specs = sorted(found_specs - _ALLOWED_PRIVATE_KERNEL_SPEC_CLASSES)
    assert not new_specs, (
        "New private *KernelSpec/*PDESpec class(es) detected outside "
        "volumential/kernels/registry.py. Reuse KernelSpec / SolverCapability "
        "from volumential.kernels.registry instead:\n"
        + "\n".join(f"  - {rel}:{name}" for rel, name in new_specs)
    )


def test_private_kernel_enum_ast_ratchet_self_check() -> None:
    """Verify the AST ratchet detects newly introduced private enums and specs."""
    synthetic = (
        "from typing import Literal\n"
        "PilotKernelKind = Literal['laplace', 'yukawa']\n"
        "CustomKernelFamily: type = Literal['stokes']\n"
        "class RogueKernelSpec:\n"
        "    pass\n"
    )
    enums, specs = _scan_module_for_private_kernel_defs(synthetic, "<synthetic>")
    assert enums == {"PilotKernelKind", "CustomKernelFamily"}
    assert specs == {"RogueKernelSpec"}


def test_dmk_sog_pareto_zero_private_kernel_enums_or_specs() -> None:
    """Lock DMK/SOG/Pareto modules at zero private kernel enums or specs."""
    prefixes = (
        "dmk/",
        "fmm/fast_volume_pareto/",
        "fmm/list1_sog_table/",
    )
    exact = frozenset({"fmm/_pareto_kernels.py", "fmm/_list1_sog_kernels.py"})
    for site_rel, site_name in (
        _ALLOWED_PRIVATE_KERNEL_ENUM_SITES | _ALLOWED_PRIVATE_KERNEL_SPEC_CLASSES
    ):
        assert not (site_rel.startswith(prefixes) or site_rel in exact), (
            f"DMK/SOG/Pareto must not re-enter allowlists: {site_rel}:{site_name}"
        )

    for py_path in sorted(_PKG_ROOT.rglob("*.py")):
        rel = py_path.relative_to(_PKG_ROOT).as_posix()
        if not (rel.startswith(prefixes) or rel in exact):
            continue
        src = py_path.read_text(encoding="utf-8")
        if not _PRIVATE_DEF_PREFILTER_RE.search(src):
            continue
        enums, specs = _scan_module_for_private_kernel_defs(src, rel)
        assert not enums and not specs, (
            f"Private kernel enum/spec found in {rel}: {enums | specs}"
        )


def test_dmk_and_pareto_free_space_parity_with_canonical_registry() -> None:
    """Verify DMK and Pareto free-space evaluators match ``CANONICAL_KERNELS``."""
    from volumential.dmk.kernels import (
        HelmholtzDMKKernel,
        LaplaceDMKKernel,
        MaxwellDMKKernel,
        StokesDMKKernel,
        YukawaDMKKernel,
    )
    from volumential.fmm.fast_volume_pareto.sog_fmm import _eval_free_space_kernel

    cases = [
        (LaplaceDMKKernel(dim=2), "laplace", 2, None),
        (LaplaceDMKKernel(dim=3), "laplace", 3, None),
        (YukawaDMKKernel(dim=2, lam=1.7), "yukawa", 2, 1.7),
        (YukawaDMKKernel(dim=3, lam=1.7), "yukawa", 3, 1.7),
        (HelmholtzDMKKernel(dim=2, k=2.3), "helmholtz", 2, 2.3),
        (HelmholtzDMKKernel(dim=3, k=2.3), "helmholtz", 3, 2.3),
        (StokesDMKKernel(dim=2), "stokes", 2, 1.0),
        (StokesDMKKernel(dim=3), "stokes", 3, 1.0),
        (MaxwellDMKKernel(k=1.9), "maxwell", 3, 1.9),
    ]
    for dmk_knl, name, dim, param in cases:
        dx = np.stack([_test_point(dim), -0.6 * _test_point(dim)], axis=0)
        got = dmk_knl.eval_free_space(dx.T)
        ref = CANONICAL_KERNELS[name].fundamental_solution_numpy(
            dx, dim=dim, param=param
        )
        if dmk_knl.n_in > 1 or dmk_knl.n_out > 1:
            ref = np.moveaxis(ref, 0, -1)
        np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-15)

    for dim in (2, 3):
        dx = np.stack([_test_point(dim), -0.8 * _test_point(dim)], axis=0)
        for name, param in (("laplace", 0.0), ("yukawa", 1.7), ("helmholtz", 2.3)):
            got = _eval_free_space_kernel(dim, name, param, dx)
            ref = CANONICAL_KERNELS[name].fundamental_solution_numpy(
                dx, dim=dim, param=None if name == "laplace" else param
            )
            np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-15)
