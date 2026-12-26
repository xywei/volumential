# SPDX-License-Identifier: MIT
"""Tests for factored O(q^4) 3D List 1 boxcode tables (xywei/volumential#283).

Verifies:
- exact muted-bubble elimination (O(q^2) active source modes) and the self-box
  particular solution of the whole density,
- B_3 equivariant 3-orbit sharing across all 26 non-self List 1 neighbors
  (6 face, 12 edge, 8 vertex) and 48-element B_3 self-interaction compression,
- machine-precision / near-machine-precision parity (< 1e-12 to 1e-14) against
  dense q^3 x q^3 List 1 tables for 3D Laplace, Yukawa, and Helmholtz across
  orders q = 4, 6, 8, 10, and 12,
- empirical O(q^4) vs O(q^6) memory scaling (>10x-50x compression at q = 8..12),
- end-to-end 3D List 1 grid matvec parity and speedup,
- opt-in wiring with ``NearFieldInteractionTable`` via ``factor_near_field_table``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from numpy.polynomial.legendre import legval3d

from volumential.fmm.list1_factored_table import (
    ALL_NONSELF_OFFSETS_3D,
    CANONICAL_NONSELF_OFFSETS_3D,
    List1FactoredConfig,
    List1FactoredTable,
    _unit_box_gl_grid_3d,
    build_canonical_dense_list1_tables,
    build_list1_factored_table,
    factor_near_field_table,
    reconstruct_dense_neighbor_via_b3,
)
from volumential.fmm.pde_conforming.basis import (
    _build_particular_solver_derivatives,
    select_chebyshev_mode_indices,
)
from volumential.tables.identity import build_identity_table, identity_cardinal_rows


def _smooth_poly_density(pts: np.ndarray) -> np.ndarray:
    """Smooth degree-3 polynomial density represented exactly on q >= 4 GL grids."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    return (
        1.0
        + 0.3 * x
        - 0.5 * y
        + 0.2 * z
        + 0.4 * x * x
        - 0.3 * x * y
        + 0.1 * z * z * z
        - 0.2 * y * y * z
    )


def _dense_apply_stencil_27(
    t_self: np.ndarray,
    canon: dict[tuple[int, int, int], np.ndarray],
    q: int,
    f_stencil: np.ndarray,
) -> np.ndarray:
    """Reference dense 27-box List 1 evaluation on the center box."""
    out = (t_self @ f_stencil[1, 1, 1]).astype(
        np.result_type(t_self.dtype, f_stencil.dtype), copy=True
    )
    for ix, sx in enumerate((-1, 0, 1)):
        for iy, sy in enumerate((-1, 0, 1)):
            for iz, sz in enumerate((-1, 0, 1)):
                if (sx, sy, sz) == (0, 0, 0):
                    continue
                t_d = reconstruct_dense_neighbor_via_b3(canon, (-sx, -sy, -sz), q)
                out += t_d @ f_stencil[ix, iy, iz]
    return out


def _dense_apply_grid(
    t_self: np.ndarray,
    dense_26: dict[tuple[int, int, int], np.ndarray],
    f_grid: np.ndarray,
    *,
    periodic: bool = False,
) -> np.ndarray:
    """Reference dense 3D List 1 matvec over a uniform (nx, ny, nz, q^3) grid."""
    nx, ny, nz, n_q = f_grid.shape
    out_dt = np.result_type(f_grid.dtype, t_self.dtype)
    out = (
        (f_grid.reshape(-1, n_q) @ t_self.T)
        .reshape(nx, ny, nz, n_q)
        .astype(out_dt, copy=True)
    )
    for delta, t_d in dense_26.items():
        dx, dy, dz = delta
        if periodic:
            sub = np.roll(
                np.roll(np.roll(f_grid, dx, axis=0), dy, axis=1), dz, axis=2
            )
            out += (sub.reshape(-1, n_q) @ t_d.T).reshape(nx, ny, nz, n_q)
        else:
            tx = slice(max(0, dx), nx + min(0, dx))
            ty = slice(max(0, dy), ny + min(0, dy))
            tz = slice(max(0, dz), nz + min(0, dz))
            sx = slice(max(0, -dx), nx + min(0, -dx))
            sy = slice(max(0, -dy), ny + min(0, -dy))
            sz = slice(max(0, -dz), nz + min(0, -dz))
            sub = f_grid[sx, sy, sz, :]
            if sub.size == 0:
                continue
            out[tx, ty, tz, :] += (sub.reshape(-1, n_q) @ t_d.T).reshape(sub.shape)
    return out


def _build_smooth_stencil_27(q: int, box_extent: float = 1.0) -> np.ndarray:
    """Sample ``_smooth_poly_density`` on a 3x3x3 box cube of width *box_extent*."""
    pts_c, _, _, _, _ = _unit_box_gl_grid_3d(q)
    f_stencil = np.empty((3, 3, 3, q**3), dtype=np.float64)
    for ix, sx in enumerate((-1, 0, 1)):
        for iy, sy in enumerate((-1, 0, 1)):
            for iz, sz in enumerate((-1, 0, 1)):
                p = box_extent * (pts_c + np.array([sx, sy, sz], dtype=np.float64))
                f_stencil[ix, iy, iz] = _smooth_poly_density(p)
    return f_stencil


# ---------------------------------------------------------------------------
# 1. Config & validation tests
# ---------------------------------------------------------------------------


def test_config_validation() -> None:
    """Validate parameter checks in List1FactoredConfig."""
    with pytest.raises(ValueError, match="quad_order"):
        List1FactoredConfig(quad_order=1)
    with pytest.raises(ValueError, match="laplace"):
        List1FactoredConfig(quad_order=4, kernel="laplace", param=1.0)
    with pytest.raises(ValueError, match="yukawa"):
        List1FactoredConfig(quad_order=4, kernel="yukawa", param=0.0)
    with pytest.raises(ValueError, match="helmholtz"):
        List1FactoredConfig(quad_order=4, kernel="helmholtz", param=0.0)
    with pytest.raises(ValueError, match="param must be finite"):
        List1FactoredConfig(quad_order=4, kernel="helmholtz", param=-1.0)
    with pytest.raises(ValueError, match="unsupported kernel"):
        List1FactoredConfig(quad_order=4, kernel="biharmonic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="box_extent"):
        List1FactoredConfig(quad_order=4, box_extent=0.0)
    with pytest.raises(ValueError, match="factoring_mode"):
        List1FactoredConfig(quad_order=4, factoring_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="svd_tol"):
        List1FactoredConfig(quad_order=4, svd_tol=1.5)


# ---------------------------------------------------------------------------
# 2. B_3 symmetry reconstruction across ALL 26 non-self neighbors & self
# ---------------------------------------------------------------------------


def test_b3_symmetry_all_26_neighbors_direct_laplace() -> None:
    """Verify B_3 3-orbit reconstruction against direct eval for all 26 neighbors."""
    q = 4
    _, pts_01, _, _, _ = _unit_box_gl_grid_3d(q)
    t_self, canon = build_canonical_dense_list1_tables(q, kernel="laplace")

    # Verify direct self-table matches stabilizer-unfolded t_self
    t_self_direct = identity_cardinal_rows(
        pts_01, q, kernel_type="Laplace", source_box_extent=1.0
    )
    assert (
        np.linalg.norm(t_self - t_self_direct) / np.linalg.norm(t_self_direct)
        < 1e-14
    )

    # Verify all 26 non-self neighbors against direct evaluation
    assert len(ALL_NONSELF_OFFSETS_3D) == 26
    assert len(CANONICAL_NONSELF_OFFSETS_3D) == 3

    for delta in ALL_NONSELF_OFFSETS_3D:
        t_direct = identity_cardinal_rows(
            pts_01 + np.asarray(delta, dtype=np.float64)[None, :],
            q,
            kernel_type="Laplace",
            source_box_extent=1.0,
        )
        t_b3 = reconstruct_dense_neighbor_via_b3(canon, delta, q)
        rel_err = np.linalg.norm(t_direct - t_b3) / np.linalg.norm(t_direct)
        assert rel_err < 1e-12, f"B_3 mismatch for delta={delta}: {rel_err:.2e}"


@pytest.mark.parametrize(
    ("kernel", "param"),
    [
        ("laplace", 0.0),
        ("yukawa", 1.5),
        ("helmholtz", 1.5),
    ],
)
def test_b3_modal_and_exact_reconstruction_all_26_neighbors(
    kernel: str, param: float
) -> None:
    """Verify factored B_3 modal and exact reconstruction across all 26 neighbors."""
    q = 6
    t_self, canon = build_canonical_dense_list1_tables(
        q,
        kernel=kernel,
        param=param,  # type: ignore[arg-type]
    )
    ft_pde = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel=kernel,  # type: ignore[arg-type]
            param=param,
            factoring_mode="pde_conforming",
            svd_tol=1e-13,
        ),
        t_self,
        canon,
    )
    ft_ex = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel=kernel,  # type: ignore[arg-type]
            param=param,
            factoring_mode="exact_orbit",
            svd_tol=1e-13,
        ),
        t_self,
        canon,
    )

    # Confirm only 3 unique canonical orbit factors are stored
    assert len(ft_pde.orbit_factors) == 3
    assert len(ft_ex.orbit_factors) == 3
    assert ft_pde.u_pde is not None and ft_pde.p_pde is not None

    rng = np.random.default_rng(123)
    f_rand = rng.standard_normal((3, q**3))
    src_act, _ = ft_pde.encode_source_boxes(f_rand)

    for delta in ALL_NONSELF_OFFSETS_3D:
        t_dense = reconstruct_dense_neighbor_via_b3(canon, delta, q)

        # Exact-orbit matrix reconstruction matches dense to < 1e-12
        t_rec_ex = ft_ex.reconstruct_neighbor_matrix(delta)
        err_ex = np.linalg.norm(t_dense - t_rec_ex) / np.linalg.norm(t_dense)
        assert err_ex < 2e-12, f"{kernel} exact_orbit delta={delta}: {err_ex:.2e}"

        # PDE-conforming B_3 modal action matches direct P_Q T_delta f (< 1e-12)
        y_direct = (ft_pde.p_pde @ t_dense @ f_rand.T).T
        y_b3 = ft_pde.apply_neighbor_modes(delta, src_act)
        err_b3 = np.linalg.norm(y_direct - y_b3) / np.linalg.norm(y_direct)
        assert err_b3 < 1e-12, f"{kernel} pde B_3 vec delta={delta}: {err_b3:.2e}"

        # Matrix-level B_3 reconstruction matches U_pde P_pde T_delta
        t_rec_pde = ft_pde.reconstruct_neighbor_matrix(delta)
        t_proj = ft_pde.u_pde @ (ft_pde.p_pde @ t_dense)
        err_proj = np.linalg.norm(t_proj - t_rec_pde) / np.linalg.norm(t_proj)
        assert err_proj < 2e-12, (
            f"{kernel} pde B_3 mat delta={delta}: {err_proj:.2e}"
        )

    # Self Weyl-chamber reconstruction is machine-exact
    t_self_rec = ft_ex.reconstruct_self_matrix()
    err_self = np.linalg.norm(t_self - t_self_rec) / np.linalg.norm(t_self)
    assert err_self < 1e-14


# ---------------------------------------------------------------------------
# 3. Muted-bubble exact nullspace & analytic self-potential verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kernel", "param"),
    [
        ("laplace", 0.0),
        ("yukawa", 1.5),
        ("helmholtz", 1.5),
    ],
)
def test_muted_bubble_exact_annihilation_and_self_potential(
    kernel: str, param: float
) -> None:
    """Double-vanishing bubbles give zero exterior potential.

    The dense self table is exact on them. The factored one is exact for Laplace
    here and has a small projection error for Yukawa and Helmholtz.
    """
    q = 6
    pts_c, _, _, _, _ = _unit_box_gl_grid_3d(q)
    x, y, z = pts_c[:, 0], pts_c[:, 1], pts_c[:, 2]
    # v(x,y,z) = Phi(x,y,z)^2 * (1 + 0.5*x - 0.3*y*z) vanishes to order 2 on dB!
    phi_x = 1.0 - 4.0 * x * x
    phi_y = 1.0 - 4.0 * y * y
    phi_z = 1.0 - 4.0 * z * z
    # Compute exact v = (phi_x * phi_y * phi_z)^2 (degree 4 in each axis <= q-1 = 5!)
    v = (phi_x * phi_y * phi_z) ** 2
    # Exact 1D d^2/dt^2 of (1 - 4 t^2)^2 = 1 - 8 t^2 + 16 t^4 is -16 + 192 t^2
    d2_px2 = -16.0 + 192.0 * x * x
    d2_py2 = -16.0 + 192.0 * y * y
    d2_pz2 = -16.0 + 192.0 * z * z
    lap_v = (
        d2_px2 * (phi_y * phi_z) ** 2
        + d2_py2 * (phi_x * phi_z) ** 2
        + d2_pz2 * (phi_x * phi_y) ** 2
    )
    sigma = (
        0.0
        if kernel == "laplace"
        else (param**2 if kernel == "yukawa" else -(param**2))
    )
    f_mut = -lap_v + sigma * v

    t_self, canon = build_canonical_dense_list1_tables(
        q,
        kernel=kernel,
        param=param,  # type: ignore[arg-type]
    )
    ft = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel=kernel,  # type: ignore[arg-type]
            param=param,
            factoring_mode="pde_conforming",
        ),
        t_self,
        canon,
    )
    assert ft.n_muted_removed == (q - 4) ** 3 == 8
    assert ft.n_src_active == q**3 - (q - 4) ** 3 == 208

    # Active projection annihilates f_mut to machine precision
    src_act, cheb_raw = ft.encode_source_boxes(f_mut[None, :])
    assert np.linalg.norm(src_act) / np.linalg.norm(cheb_raw) < 1e-13

    # Dense non-self canonical neighbors also annihilate f_mut to machine precision
    for c_delta, t_c in canon.items():
        ext_norm = np.linalg.norm(t_c @ f_mut) / (
            np.linalg.norm(t_c) * np.linalg.norm(f_mut)
        )
        assert ext_norm < 1e-13, f"{kernel} muted leak on {c_delta}: {ext_norm:.2e}"

    # The dense self table reproduces v to roundoff.
    u_self_dense = t_self @ f_mut
    assert np.linalg.norm(u_self_dense - v) / np.linalg.norm(v) < 1e-13
    # The factored one projects v - u_p like any other remainder. For Laplace and
    # this bubble that is a harmonic polynomial of degree 12, which the target
    # basis holds exactly; for Yukawa and Helmholtz it is not a polynomial, and
    # its truncation error remains.
    u_self_fact = ft.apply_stencil_27({(0, 0, 0): f_mut})
    tol = 1e-13 if kernel == "laplace" else 3e-6
    assert np.linalg.norm(u_self_fact - v) / np.linalg.norm(v) < tol


@pytest.mark.parametrize(
    ("kernel", "param", "box_extent"),
    [("laplace", 0.0, 1.0), ("yukawa", 1.5, 1.0), ("helmholtz", 8.0, 0.5)],
)
def test_self_operator_takes_particular_solution_of_whole_density(
    kernel: str, param: float, box_extent: float
) -> None:
    """The self operator is ``S + U P (T_self - S)`` on every nodal density.

    ``S`` is the polynomial particular solution of the whole density, so the
    identity must hold for muted modes too, not only for active ones.
    """
    q = 6
    sigma = {"laplace": 0.0, "yukawa": param**2, "helmholtz": -(param**2)}[kernel]
    pts_c, _, _, _, _ = _unit_box_gl_grid_3d(q)
    t_self, canon = build_canonical_dense_list1_tables(
        q,
        kernel=kernel,  # type: ignore[arg-type]
        param=param,
        box_extent=box_extent,
    )
    ft = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel=kernel,  # type: ignore[arg-type]
            param=param,
            box_extent=box_extent,
        ),
        t_self,
        canon,
    )
    assert ft.n_muted_removed > 0
    assert ft.u_pde is not None and ft.p_pde is not None

    modes = select_chebyshev_mode_indices(3, q, "max")
    s_modes = _build_particular_solver_derivatives(
        3, modes, pts_c.T, sigma_hat=sigma * box_extent**2
    )[(0, 0, 0)]
    _, nodal_to_cheb = ft.encode_source_boxes(np.eye(q**3))
    s_nodal = box_extent**2 * s_modes @ nodal_to_cheb.T
    expected = s_nodal + ft.u_pde @ (ft.p_pde @ (t_self - s_nodal))
    err = np.max(np.abs(ft.reconstruct_self_matrix() - expected))
    assert err < 1e-12 * np.max(np.abs(expected)), f"{kernel}: {err:.2e}"


# ---------------------------------------------------------------------------
# 4. Accuracy across orders q = 4, 6, 8, 10 (and q = 12 for Laplace)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [4, 6, 8, 10])
def test_laplace_accuracy_orders_4_to_10(q: int) -> None:
    """Verify < 1e-11..1e-14 accuracy for 3D Laplace across q = 4, 6, 8, 10."""
    t_self, canon = build_canonical_dense_list1_tables(q, kernel="laplace")
    f_stencil = _build_smooth_stencil_27(q)
    u_dense = _dense_apply_stencil_27(t_self, canon, q, f_stencil)

    ft_pde = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel="laplace",
            factoring_mode="pde_conforming",
            svd_tol=1e-13,
        ),
        t_self,
        canon,
    )
    ft_ex = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel="laplace",
            factoring_mode="exact_orbit",
            svd_tol=1e-13,
        ),
        t_self,
        canon,
    )

    u_pde = ft_pde.apply_stencil_27(f_stencil)
    u_ex = ft_ex.apply_stencil_27(f_stencil)

    err_pde = np.linalg.norm(u_dense - u_pde) / np.linalg.norm(u_dense)
    err_ex = np.linalg.norm(u_dense - u_ex) / np.linalg.norm(u_dense)
    # q=6 has p=12 with ~3.7e-12; q=4,8,10 reach ~1e-14..1e-15!
    pde_tol = 5e-12 if q == 6 else 1e-13
    assert err_pde < pde_tol, f"Laplace q={q} pde err={err_pde:.2e}"
    assert err_ex < 1e-13, f"Laplace q={q} exact_orbit err={err_ex:.2e}"

    # Verify exact_orbit single-matrix error on all 3 canonical orbits
    for d in CANONICAL_NONSELF_OFFSETS_3D:
        t_rec = ft_ex.reconstruct_neighbor_matrix(d)
        rel = np.linalg.norm(canon[d] - t_rec) / np.linalg.norm(canon[d])
        assert rel < 2e-12, f"Laplace q={q} orbit {d} matrix err={rel:.2e}"


@pytest.mark.parametrize(
    ("kernel", "param", "q"),
    [
        ("yukawa", 1.5, 4),
        ("yukawa", 1.5, 6),
        ("yukawa", 1.5, 8),
        ("yukawa", 1.5, 10),
        ("helmholtz", 1.5, 4),
        ("helmholtz", 1.5, 6),
        ("helmholtz", 1.5, 8),
        ("helmholtz", 1.5, 10),
    ],
)
def test_yukawa_and_helmholtz_accuracy_orders_4_to_10(
    kernel: str, param: float, q: int
) -> None:
    """Verify near-machine-precision accuracy for 3D Yukawa and Helmholtz."""
    t_self, canon = build_canonical_dense_list1_tables(
        q,
        kernel=kernel,
        param=param,  # type: ignore[arg-type]
    )
    f_stencil = _build_smooth_stencil_27(q)
    u_dense = _dense_apply_stencil_27(t_self, canon, q, f_stencil)

    ft_pde = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel=kernel,  # type: ignore[arg-type]
            param=param,
            factoring_mode="pde_conforming",
            svd_tol=1e-13,
        ),
        t_self,
        canon,
    )
    ft_ex = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel=kernel,  # type: ignore[arg-type]
            param=param,
            factoring_mode="exact_orbit",
            svd_tol=1e-13,
        ),
        t_self,
        canon,
    )

    u_pde = ft_pde.apply_stencil_27(f_stencil)
    u_ex = ft_ex.apply_stencil_27(f_stencil)

    err_pde = np.linalg.norm(u_dense - u_pde) / np.linalg.norm(u_dense)
    err_ex = np.linalg.norm(u_dense - u_ex) / np.linalg.norm(u_dense)
    pde_tol = 2e-11 if q == 6 else 5e-13
    assert err_pde < pde_tol, f"{kernel} q={q} pde err={err_pde:.2e}"
    assert err_ex < 1e-13, f"{kernel} q={q} exact_orbit err={err_ex:.2e}"


@pytest.mark.parametrize(
    ("kernel", "param"),
    [("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 4.0)],
)
def test_full_degree_and_oscillatory_density_accuracy(
    kernel: str, param: float
) -> None:
    """Densities with content in every tensor mode keep their accuracy.

    The degree-3 density of the other tests has no muted content and cannot
    see this: with the particular solution of the active part alone these
    errors were about 1e-6 at the default degree.
    """
    q = 8
    t_self, canon = build_canonical_dense_list1_tables(
        q,
        kernel=kernel,  # type: ignore[arg-type]
        param=param,
    )
    ft = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel=kernel,  # type: ignore[arg-type]
            param=param,
        ),
        t_self,
        canon,
    )
    pts_c, _, _, _, _ = _unit_box_gl_grid_3d(q)
    offsets = np.stack(
        np.meshgrid(*([np.arange(-1.0, 2.0)] * 3), indexing="ij"), axis=-1
    )
    pts = offsets[:, :, :, None, :] + pts_c
    coeffs = np.random.default_rng(987).standard_normal((q, q, q))
    full = legval3d(*np.moveaxis(pts / 1.5, -1, 0), coeffs)
    wave = np.cos(4.0 * (pts @ np.array([0.48, 0.6, 0.64])) + 0.3)

    for name, f_stencil, tol in (("full degree", full, 5e-8), ("wave", wave, 1e-10)):
        exact = _dense_apply_stencil_27(t_self, canon, q, f_stencil)
        err = np.max(np.abs(ft.apply_stencil_27(f_stencil) - exact))
        err /= np.max(np.abs(exact))
        assert err < tol, f"{kernel} {name}: {err:.2e}"


def test_non_unit_box_extent_scaling() -> None:
    """Verify physical box_extent != 1.0 scaling across Laplace/Yukawa/Helmholtz."""
    q = 6
    h = 0.5
    f_stencil = _build_smooth_stencil_27(q, box_extent=h)
    for kernel, param in (("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 2.0)):
        t_self, canon = build_canonical_dense_list1_tables(
            q,
            kernel=kernel,
            param=param,
            box_extent=h,  # type: ignore[arg-type]
        )
        u_dense = _dense_apply_stencil_27(t_self, canon, q, f_stencil)
        ft = List1FactoredTable.from_canonical_tables(
            List1FactoredConfig(
                quad_order=q,
                kernel=kernel,  # type: ignore[arg-type]
                param=param,
                box_extent=h,
                factoring_mode="pde_conforming",
            ),
            t_self,
            canon,
        )
        u_fact = ft.apply_stencil_27(f_stencil)
        rel = np.linalg.norm(u_dense - u_fact) / np.linalg.norm(u_dense)
        assert rel < 1e-11, f"{kernel} h={h} rel err={rel:.2e}"


# ---------------------------------------------------------------------------
# 5. Empirical O(q^4) vs O(q^6) memory scaling & high-order q = 12 compression
# ---------------------------------------------------------------------------


def test_empirical_oq4_memory_scaling_and_high_order_q12() -> None:
    """Verify empirical O(q^4) vs O(q^6) scaling and >10x-50x compression."""
    orders = (4, 6, 8, 10, 12)
    dense_bytes: list[int] = []
    pde_core_bytes: list[int] = []
    pde_compact_bytes: list[int] = []
    ex_core_bytes: list[int] = []

    for q in orders:
        t_self, canon = build_canonical_dense_list1_tables(q, kernel="laplace")

        # Default high-precision PDE-conforming mode
        ft_pde = List1FactoredTable.from_canonical_tables(
            List1FactoredConfig(
                quad_order=q,
                kernel="laplace",
                factoring_mode="pde_conforming",
                svd_tol=1e-13,
            ),
            t_self,
            canon,
        )
        rep_pde = ft_pde.memory_report()

        # Compact (q+2)^2 PDE-conforming mode (harm_deg = q + 1)
        ft_compact = List1FactoredTable.from_canonical_tables(
            List1FactoredConfig(
                quad_order=q,
                kernel="laplace",
                factoring_mode="pde_conforming",
                harm_deg=q + 1,
                svd_tol=None,
            ),
            t_self,
            canon,
        )
        rep_compact = ft_compact.memory_report()
        assert rep_compact.n_tgt_modes == (q + 2) ** 2

        # Exact matrix-level orbit-factored mode
        ft_ex = List1FactoredTable.from_canonical_tables(
            List1FactoredConfig(
                quad_order=q,
                kernel="laplace",
                factoring_mode="exact_orbit",
                svd_tol=1e-13,
            ),
            t_self,
            canon,
        )
        rep_ex = ft_ex.memory_report()

        dense_bytes.append(rep_pde.dense_26_neighbors_bytes)
        pde_core_bytes.append(rep_pde.factored_cores_bytes)
        pde_compact_bytes.append(rep_compact.factored_cores_bytes)
        ex_core_bytes.append(rep_ex.factored_cores_bytes)

        if q == 8:
            assert rep_pde.neighbor_compression_ratio > 15.0
            assert rep_ex.neighbor_compression_ratio > 10.0
            assert rep_compact.neighbor_compression_ratio > 50.0
        elif q == 10:
            assert rep_pde.neighbor_compression_ratio > 25.0
            assert rep_ex.neighbor_compression_ratio > 15.0
        elif q == 12:
            assert rep_pde.neighbor_compression_ratio > 50.0
            assert rep_pde.total_compression_ratio > 25.0
            assert rep_ex.neighbor_compression_ratio > 20.0
            assert rep_compact.neighbor_compression_ratio > 100.0
            # Verify q = 12 accuracy on smooth 27-box stencil!
            f_st = _build_smooth_stencil_27(q)
            u_dense = _dense_apply_stencil_27(t_self, canon, q, f_st)
            err_pde_12 = np.linalg.norm(
                u_dense - ft_pde.apply_stencil_27(f_st)
            ) / np.linalg.norm(u_dense)
            err_ex_12 = np.linalg.norm(
                u_dense - ft_ex.apply_stencil_27(f_st)
            ) / np.linalg.norm(u_dense)
            assert err_pde_12 < 1e-12, f"q=12 pde err={err_pde_12:.2e}"
            assert err_ex_12 < 1e-13, f"q=12 exact err={err_ex_12:.2e}"

    # Verify empirical log-log scaling slope on q = 6, 8, 10, 12:
    # dense must match ~6.0; factored modes must match <= 4.3 (O(q^4) vs O(q^6)!)
    log_q = np.log(np.array(orders[1:], dtype=np.float64))
    slope_dense = float(np.polyfit(log_q, np.log(dense_bytes[1:]), 1)[0])
    slope_pde = float(np.polyfit(log_q, np.log(pde_core_bytes[1:]), 1)[0])
    slope_compact = float(np.polyfit(log_q, np.log(pde_compact_bytes[1:]), 1)[0])
    slope_ex = float(np.polyfit(log_q, np.log(ex_core_bytes[1:]), 1)[0])

    assert abs(slope_dense - 6.0) < 1e-10
    assert slope_pde < 4.2, (
        f"Expected O(q^4) scaling for pde cores, got slope={slope_pde:.2f}"
    )
    assert slope_compact < 4.4, (
        f"Expected O(q^4) scaling for compact cores, got slope={slope_compact:.2f}"
    )
    assert slope_ex < 4.5, (
        f"Expected near-O(q^4) scaling for exact_orbit, got slope={slope_ex:.2f}"
    )


# ---------------------------------------------------------------------------
# 6. End-to-end 3D List 1 grid matvec parity & speedup
# ---------------------------------------------------------------------------


def test_end_to_end_3d_grid_matvec_parity_and_speedup() -> None:
    """Verify end-to-end 3D List 1 grid matvec parity and wall-clock speedup."""
    q = 8
    t_self, canon = build_canonical_dense_list1_tables(q, kernel="laplace")
    dense_26 = {
        d: reconstruct_dense_neighbor_via_b3(canon, d, q)
        for d in ALL_NONSELF_OFFSETS_3D
    }

    ft_pde = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel="laplace",
            factoring_mode="pde_conforming",
            svd_tol=1e-13,
        ),
        t_self,
        canon,
    )
    ft_ex = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel="laplace",
            factoring_mode="exact_orbit",
            svd_tol=1e-13,
        ),
        t_self,
        canon,
    )

    pts_c, _, _, _, _ = _unit_box_gl_grid_3d(q)
    f_grid = np.empty((4, 4, 4, q**3), dtype=np.float64)
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                p = pts_c + np.array(
                    [ix - 1.5, iy - 1.5, iz - 1.5], dtype=np.float64
                )
                f_grid[ix, iy, iz] = _smooth_poly_density(p)

    # Warm up and take best-of-3 timings to avoid noisy CI jitter
    _ = ft_pde.apply_grid(f_grid)
    _ = _dense_apply_grid(t_self, dense_26, f_grid)

    u_pde = ft_pde.apply_grid(f_grid)
    u_dense = _dense_apply_grid(t_self, dense_26, f_grid)
    u_ex = ft_ex.apply_grid(f_grid)

    # Interior boxes have complete 27-box neighborhoods where face jumps cancel
    err_pde_int = np.linalg.norm(
        u_dense[1:3, 1:3, 1:3] - u_pde[1:3, 1:3, 1:3]
    ) / np.linalg.norm(u_dense[1:3, 1:3, 1:3])
    err_ex_all = np.linalg.norm(u_dense - u_ex) / np.linalg.norm(u_dense)
    assert err_pde_int < 1e-13, f"Interior 3D grid pde err={err_pde_int:.2e}"
    assert err_ex_all < 1e-13, f"Full 3D grid exact_orbit err={err_ex_all:.2e}"

    # Verify measurable wall-clock speedup on compact O(q^4) PDE basis
    ft_fast = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(
            quad_order=q,
            kernel="laplace",
            factoring_mode="pde_conforming",
            harm_deg=q + 1,
            svd_tol=1e-13,
        ),
        t_self,
        canon,
    )
    def _best_time(fn) -> float:
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
        return best

    _ = ft_fast.apply_grid(f_grid)
    dt_fast = _best_time(lambda: ft_fast.apply_grid(f_grid))
    dt_dense = _best_time(lambda: _dense_apply_grid(t_self, dense_26, f_grid))
    assert dt_fast < dt_dense, (
        f"Expected factored matvec ({dt_fast * 1e3:.1f}ms) faster than dense "
        f"({dt_dense * 1e3:.1f}ms)"
    )

    # Also verify periodic BC parity on a 3x3x3 smooth periodic grid (sin/cos)
    f_per = np.empty((3, 3, 3, q**3), dtype=np.float64)
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                p = pts_c + np.array([ix, iy, iz], dtype=np.float64)
                f_per[ix, iy, iz] = (
                    np.sin(2.0 * np.pi * p[:, 0] / 3.0)
                    * np.cos(2.0 * np.pi * p[:, 1] / 3.0)
                    * np.cos(2.0 * np.pi * p[:, 2] / 3.0)
                )
    u_dense_per = _dense_apply_grid(t_self, dense_26, f_per, periodic=True)
    u_pde_per = ft_pde.apply_grid(f_per, periodic=True)
    u_ex_per = ft_ex.apply_grid(f_per, periodic=True)
    # Periodic sin/cos on 3 boxes has ~1e-6 face-interpolation jump at q=8;
    # PDE mode resolves the smooth field to that discretization level, while
    # exact_orbit reproduces the dense operator to < 1e-13.
    assert (
        np.linalg.norm(u_dense_per - u_pde_per) / np.linalg.norm(u_dense_per) < 1e-6
    )
    assert (
        np.linalg.norm(u_dense_per - u_ex_per) / np.linalg.norm(u_dense_per) < 1e-13
    )

    # Periodic constant mode is exact on the grid -> PDE mode hits < 1e-13
    f_per_const = np.ones((3, 3, 3, q**3), dtype=np.float64)
    u_d_c = _dense_apply_grid(t_self, dense_26, f_per_const, periodic=True)
    u_p_c = ft_pde.apply_grid(f_per_const, periodic=True)
    assert np.linalg.norm(u_d_c - u_p_c) / np.linalg.norm(u_d_c) < 1e-13

    # Verify exact_orbit parity even on non-smooth random white-noise inputs
    rng = np.random.default_rng(7)
    f_rand = rng.standard_normal((2, 2, 2, q**3))
    u_d_r = _dense_apply_grid(t_self, dense_26, f_rand)
    u_e_r = ft_ex.apply_grid(f_rand)
    assert np.linalg.norm(u_d_r - u_e_r) / np.linalg.norm(u_d_r) < 1e-12


# ---------------------------------------------------------------------------
# 7. Opt-in wiring with NearFieldInteractionTable & dict stencil API
# ---------------------------------------------------------------------------


def test_factor_near_field_table_bridge() -> None:
    """Verify opt-in factor_near_field_table bridge against build_identity_table."""
    q = 4
    nft, _ = build_identity_table(
        3, "Laplace", q, source_box_level=0, root_extent=1.0
    )
    ft_pde = factor_near_field_table(
        nft, kernel="laplace", factoring_mode="pde_conforming"
    )
    ft_ex = factor_near_field_table(
        nft, kernel="laplace", factoring_mode="exact_orbit", svd_tol=1e-13
    )

    # Compare against direct build_list1_factored_table
    ft_direct = build_list1_factored_table(
        List1FactoredConfig(
            quad_order=q, kernel="laplace", factoring_mode="exact_orbit"
        )
    )
    f_stencil = _build_smooth_stencil_27(q)
    u_ref = ft_direct.apply_stencil_27(f_stencil)
    u_pde = ft_pde.apply_stencil_27(f_stencil)
    u_ex = ft_ex.apply_stencil_27(f_stencil)
    assert np.linalg.norm(u_ref - u_pde) / np.linalg.norm(u_ref) < 1e-13
    assert np.linalg.norm(u_ref - u_ex) / np.linalg.norm(u_ref) < 1e-13

    # Also test Mapping-based apply_stencil_27 API
    stencil_dict = {
        (-sx, -sy, -sz): f_stencil[ix, iy, iz]
        for ix, sx in enumerate((-1, 0, 1))
        for iy, sy in enumerate((-1, 0, 1))
        for iz, sz in enumerate((-1, 0, 1))
    }
    u_dict_pde = ft_pde.apply_stencil_27(stencil_dict)
    u_dict_ex = ft_ex.apply_stencil_27(stencil_dict)
    assert np.linalg.norm(u_ref - u_dict_pde) / np.linalg.norm(u_ref) < 1e-13
    assert np.linalg.norm(u_ref - u_dict_ex) / np.linalg.norm(u_ref) < 1e-13
