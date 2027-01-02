# SPDX-License-Identifier: MIT
"""Tests for ``volumential.source`` wideband Helmholtz routing & two-level LS."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from sumpy.kernel import HelmholtzKernel, LaplaceKernel

from volumential import VolumePotentialSource, create_array_context
from volumential.solvers import (
    build_lippmann_schwinger_operator,
    gmres,
    two_level_lippmann_schwinger_solve,
)


def _eval_helmholtz_gaussian_exact(
    coords: tuple[np.ndarray, ...], *, alpha: float, k_val: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(u, f)`` for ``-(Delta + k^2) u = f`` with Gaussian ``u``."""
    dim = len(coords)
    r2 = sum(c * c for c in coords)
    u = np.exp(-alpha * r2)
    # -Delta u = 2*alpha*(dim - 2*alpha*r^2)*u
    neg_lap_u = 2.0 * alpha * (dim - 2.0 * alpha * r2) * u
    f = neg_lap_u - (k_val**2) * u
    return u.astype(np.complex128), f.astype(np.complex128)


@pytest.mark.parametrize("dim,q_order,nlevels", [(2, 4, 3), (3, 3, 2)])
def test_volume_potential_source_wideband_helmholtz_2d_and_3d(
    fp64_queue, tmp_path, dim: int, q_order: int, nlevels: int
) -> None:
    """``backend='wideband_helmholtz'`` matches manufactured & sumpy potentials."""
    actx = create_array_context(fp64_queue)
    k_val = 4.0 if dim == 2 else 3.0
    alpha = 50.0 if dim == 2 else 22.0
    bbox = tuple((-0.5, 0.5) for _ in range(dim))
    cache_path = tmp_path / f"wb_helm_{dim}d.sqlite"

    src_wb = VolumePotentialSource.from_box(
        actx,
        q_order=q_order,
        nlevels=nlevels,
        bbox=bbox,
        backend="wideband_helmholtz",
        dmk_eps=1e-8,
        table_cache_path=cache_path,
        extra_kwargs={"num_threads": 2},
    )
    src_sumpy = src_wb.copy(
        backend="sumpy", fmm_order=10, pde_conforming=False, extra_kwargs={}
    )

    coords = src_wb.nodes_numpy()
    u_exact, f_np = _eval_helmholtz_gaussian_exact(
        coords, alpha=alpha, k_val=k_val
    )

    knl = HelmholtzKernel(dim)
    u_wb = src_wb.evaluate(knl, f_np, k=k_val, to_numpy=True)
    u_sumpy = src_sumpy.evaluate(knl, f_np, k=k_val, to_numpy=True)

    rel_vs_sumpy = float(
        np.linalg.norm(u_wb - u_sumpy) / np.linalg.norm(u_sumpy)
    )
    rel_vs_exact = float(
        np.linalg.norm(u_wb - u_exact) / np.linalg.norm(u_exact)
    )
    assert rel_vs_sumpy < 1e-6, (
        f"{dim}D wideband vs sumpy mismatch: {rel_vs_sumpy:.3e}"
    )
    tol_exact = 1e-2 if dim == 2 else 1.5e-1
    assert rel_vs_exact < tol_exact, (
        f"{dim}D wideband vs exact error: {rel_vs_exact:.3e}"
    )

    # Alias backend="wideband" routes identically
    src_alias = src_wb.copy(backend="wideband", dmk_eps=1e-8)
    u_alias = src_alias.evaluate(knl, f_np, k=k_val, to_numpy=True)
    np.testing.assert_allclose(u_alias, u_wb, rtol=1e-13, atol=1e-14)


def test_volume_potential_source_wideband_far_field_only_and_adapter(
    fp64_queue,
) -> None:
    """Far-field-only routing and ``make_wideband_far_field_evaluator`` match."""
    actx = create_array_context(fp64_queue)
    k_val = 6.0
    src = VolumePotentialSource.from_box(
        actx,
        q_order=3,
        nlevels=3,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        backend="wideband_helmholtz",
        dmk_eps=1e-8,
        extra_kwargs={"include_near_field": False, "ncrit": 24, "num_threads": 2},
    )
    x, y = src.nodes_numpy()
    f_dof_np = np.exp(-30.0 * (x * x + y * y)).astype(np.complex128)
    u_ff_source = src.evaluate(HelmholtzKernel(2), f_dof_np, k=k_val, to_numpy=True)

    # Direct adapter from VolumePotentialSource.make_wideband_far_field_evaluator
    adapter = src.make_wideband_far_field_evaluator(
        k=k_val, tol=1e-8, include_near_field=False, ncrit=24, num_threads=2
    )
    assert adapter.dim == 2
    assert adapter.config.include_near_field is False
    f_bt = src.boxtree_from_dof(actx, src.dof_from_numpy(f_dof_np)).get(actx.queue)
    u_ff_bt = adapter(f_bt)
    u_ff_direct = src.to_numpy(src.dof_from_boxtree(actx, u_ff_bt))
    rel = float(
        np.linalg.norm(u_ff_source - u_ff_direct) / np.linalg.norm(u_ff_direct)
    )
    assert rel < 1e-12


def test_wideband_source_paired_with_two_level_lippmann_schwinger(
    fp64_queue, tmp_path
) -> None:
    """Pair ``VolumePotentialSource('wideband_helmholtz')`` with two-level LS."""
    actx = create_array_context(fp64_queue)
    k_val = 5.0
    knl = HelmholtzKernel(2)
    cache_path = tmp_path / "wb_ls_pair.sqlite"

    src_fine = VolumePotentialSource.from_box(
        actx,
        q_order=3,
        nlevels=3,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        backend="wideband_helmholtz",
        dmk_eps=1e-9,
        table_cache_path=cache_path,
        extra_kwargs={"num_threads": 2},
    )
    # Coarse-accuracy / narrow-precision wideband preconditioner on same mesh
    src_coarse = src_fine.copy(
        backend="wideband_helmholtz",
        dmk_eps=1e-3,
        extra_kwargs={"dtype": "complex64", "num_threads": 2},
    )

    x, y = src_fine.nodes_numpy()
    r2 = x * x + y * y
    q_np = 3.2 * np.exp(-16.0 * r2)
    u_inc = np.exp(1j * k_val * x).astype(np.complex128)

    a_fine = build_lippmann_schwinger_operator(
        lambda u: src_fine.evaluate(knl, u, k=k_val, to_numpy=True),
        q_np,
        wavenumber=k_val,
        contrast_side="left",
    )
    a_coarse = build_lippmann_schwinger_operator(
        lambda u: src_coarse.evaluate(knl, u, k=k_val, to_numpy=True),
        q_np,
        wavenumber=k_val,
        contrast_side="left",
    )

    ref = gmres(a_fine, u_inc, rtol=1e-8, maxiter=80, verify_true_residual=True)
    assert ref.converged is True
    assert ref.iterations >= 6

    res_2l = two_level_lippmann_schwinger_solve(
        a_fine,
        u_inc,
        coarse_matvec=a_coarse,
        rtol=1e-8,
        coarse_rtol=1e-2,
        maxiter=20,
        verify_true_residual=True,
    )
    assert res_2l.converged is True
    assert res_2l.true_rel_residual is not None
    assert res_2l.true_rel_residual < 1e-8
    assert res_2l.iterations <= 4
    assert res_2l.iterations < ref.iterations
    rel_diff = float(np.linalg.norm(res_2l.x - ref.x) / np.linalg.norm(ref.x))
    assert rel_diff < 1e-7


def test_wideband_source_validation_and_lazy_import_guard(
    fp64_queue, monkeypatch
) -> None:
    """Validate error messages for non-Helmholtz kernel, k=0, and missing mod."""
    actx = create_array_context(fp64_queue)
    src = VolumePotentialSource.from_box(
        actx,
        q_order=2,
        nlevels=2,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        backend="wideband_helmholtz",
        dmk_eps=1e-6,
    )
    f = np.ones(src.ndofs, dtype=np.float64)

    with pytest.raises(ValueError, match="HelmholtzKernel only"):
        src.evaluate(LaplaceKernel(2), f, to_numpy=True)
    with pytest.raises(ValueError, match="nonzero wavenumber"):
        src.evaluate(HelmholtzKernel(2), f, k=0.0, to_numpy=True)

    # Simulate missing wideband module via lazy import guard
    orig_import = importlib.import_module

    def _blocked_import(name: str, package=None):
        if name.startswith("volumential.fmm.wideband_helmholtz_"):
            raise ImportError(f"blocked {name}")
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _blocked_import)
    with pytest.raises(ImportError, match="wideband_helmholtz_2d"):
        src.make_wideband_far_field_evaluator(k=3.0)
