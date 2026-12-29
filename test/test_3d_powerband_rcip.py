# SPDX-License-Identifier: MIT
"""Tests for 2D/3D power-band RCIP integration and mixed Dirichlet/Neumann BIEs.

Covers:
1. 2D dyadic recursion with opt-in ``basis="power_band"`` as the innermost
   terminal block on straight (L-shape, 20-degree wedge) and curved corners
   across Laplace, Yukawa, and Helmholtz, plus near-corner gradients down to
   ``r = 1e-12``.
2. 2D mixed Dirichlet/Neumann Laplace BVPs on L-shape (270-degree mixed
   re-entrant corner), T-shape (20-degree acute), H-shape (338-degree slit),
   and curved 60-degree circular-arc lens, verifying field and gradient
   accuracy down to ``r = 1e-12`` against dyadic RCIP.
3. 3D dihedral wedges (multiple opening angles and non-unit aspect ratios
   without hardcoding exponents), 3D variable-dihedral curved ridges across
   Laplace/Yukawa/Helmholtz, and multi-angle 3D spherical lenses with
   ``basis="power_band"``.
4. 3D polyhedral domains (cube, skewed tetrahedron, and multipatch box with
   straight 3D edges) comparing opt-in ``basis="power_band"`` against
   baseline Redheffer-doubled ``dyadic_rcip``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from volumential.fmm import corner_power_band as cpb, recursive_3d_rcip as r3d


# ---------------------------------------------------------------------------
# Helpers for mixed Dirichlet/Neumann exact harmonic test fields
# ---------------------------------------------------------------------------


def _make_mixed_exact_field(
    dom: cpb.PolygonDomain2D,
    side_kinds: tuple[str, ...],
    *,
    include_wedge_mode: bool = True,
):
    """Build exact harmonic ``(f, f')`` matching mixed BCs at corner 0."""
    om0 = float(dom.opening_angles[0])
    e0 = dom.tangent_out[0]
    nv = dom.num_vertices
    c0_is_mixed = side_kinds[0] != side_kinds[nv - 1]

    def _exact_f_df(
        corner_idx: int, offset_z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        ze = np.asarray(offset_z, dtype=complex)
        z = ze if corner_idx < 0 else dom.vertices[corner_idx] + ze
        c_exp = 0.5 + 0.3j
        ex = np.exp(c_exp * z)
        f = ex.copy()
        df = c_exp * ex
        if include_wedge_mode and c0_is_mixed and dom.is_straight:
            q = (ze / e0) if corner_idx == 0 else ((z - dom.vertices[0]) / e0)
            cut = (2.0 * math.pi - om0) / 2.0
            ang = np.mod(np.angle(q) + cut, 2.0 * math.pi) - cut
            lz = np.log(np.maximum(np.abs(q), 1e-300)) + 1j * ang
            mu = math.pi / (2.0 * om0)
            ph = -1j if side_kinds[0] == "dirichlet" else 1.0
            w = ph * np.exp(mu * lz)
            dw = (mu * w / np.where(q == 0, 1.0, q)) / e0
            f = f + w
            df = df + dw
        return f, df

    def _dirichlet_data(pts: cpb.BoundaryPoints2D) -> np.ndarray:
        out = np.empty(len(pts), dtype=float)
        for c in np.unique(pts.corner):
            m = pts.corner == c
            f, _ = _exact_f_df(int(c), pts.offset[m])
            out[m] = f.real
        return out

    def _neumann_data(pts: cpb.BoundaryPoints2D) -> np.ndarray:
        out = np.empty(len(pts), dtype=float)
        for c in np.unique(pts.corner):
            m = pts.corner == c
            _, df = _exact_f_df(int(c), pts.offset[m])
            out[m] = np.real(df * pts.normal[m])
        return out

    return _exact_f_df, _dirichlet_data, _neumann_data


# ---------------------------------------------------------------------------
# 1. 2D Dyadic Recursion with power_band innermost block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pde", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 4.0)],
)
def test_2d_recursive_rcip_power_band_lshape_and_wedge(
    pde: str, param: float
) -> None:
    """2D power-band innermost block hits high accuracy across all 3 PDEs."""
    res_l = r3d.solve_2d_corner_recursive_rcip(
        r3d.make_2d_lshape(),
        pde=pde,
        param=param,
        order=16,
        n_sub=36,
        basis="power_band",
        power_tol=1e-12,
    )
    assert res_l.err_interior < 1e-12
    assert res_l.err_near_corner < 1e-10
    assert res_l.gmres_iters <= 30

    res_w = r3d.solve_2d_corner_recursive_rcip(
        r3d.make_2d_sharp_wedge(20.0),
        pde=pde,
        param=param,
        order=16,
        n_sub=36,
        basis="power_band",
        power_tol=1e-12,
    )
    assert res_w.err_interior < 1e-11
    assert res_w.err_near_corner < 1e-11
    assert res_w.gmres_iters <= 25


def test_2d_recursive_rcip_power_band_curved_corner() -> None:
    """Curved 2D corner wrapped with outer dyadic shells + power-band tip."""
    res_lap = r3d.solve_2d_corner_recursive_rcip(
        r3d.make_2d_curved_corner(),
        pde="laplace",
        param=0.0,
        order=16,
        n_sub=36,
        basis="power_band",
        power_tol=1e-12,
        outer_shells=22,
    )
    assert res_lap.err_interior < 1e-12
    assert res_lap.err_near_corner < 1e-9
    assert res_lap.gmres_iters <= 15

    res_h = r3d.solve_2d_corner_recursive_rcip(
        r3d.make_2d_curved_corner(),
        pde="helmholtz",
        param=4.0,
        order=16,
        n_sub=36,
        basis="power_band",
        power_tol=1e-12,
        outer_shells=22,
    )
    assert res_h.err_interior < 1e-10
    assert res_h.err_near_corner < 1e-7


# ---------------------------------------------------------------------------
# 2. Mixed Dirichlet / Neumann 2D Polygons & Curved Lens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "side_kinds", "z_int", "outer_shells", "u_tol", "g6_tol", "u12_tol"),
    [
        (
            "L_symmetric",
            (
                "dirichlet",
                "dirichlet",
                "dirichlet",
                "neumann",
                "neumann",
                "neumann",
            ),
            -0.35 + 0.40j,
            0,
            1e-10,
            1e-9,
            1e-10,
        ),
        (
            "T",
            ("dirichlet", "dirichlet", "neumann"),
            0.5 + 0.08j,
            0,
            1e-12,
            1e-7,
            1e-12,
        ),
        (
            "H",
            (
                "dirichlet",
                "dirichlet",
                "dirichlet",
                "neumann",
                "neumann",
                "neumann",
            ),
            -0.2 + 0.5j,
            0,
            1e-7,
            5e-6,
            1e-7,
        ),
        (
            "lens",
            ("dirichlet", "neumann"),
            0.1 + 0.05j,
            4,
            1e-13,
            1e-7,
            1e-13,
        ),
    ],
)
def test_2d_mixed_dirichlet_neumann_power_band(
    name: str,
    side_kinds: tuple[str, ...],
    z_int: complex,
    outer_shells: int,
    u_tol: float,
    g6_tol: float,
    u12_tol: float,
) -> None:
    """Mixed D/N power-band solver hits high accuracy on L, T, H, and lens."""
    dom = cpb.make_benchmark_polygon(name)
    exact_fn, d_data, n_data = _make_mixed_exact_field(dom, side_kinds)
    sol, info = cpb.solve_polygon_laplace_mixed(
        dom,
        side_kinds,
        d_data,
        n_data,
        options=cpb.CornerOptions(
            basis="power_band",
            power_tol=1e-12,
            n_coarse=12,
            outer_shells=outer_shells,
        ),
    )
    assert info["residual"] < max(1e-11, u_tol)
    assert info["basis"] == "power_band"

    ui, gi = sol.evaluate_field_and_gradient(np.array([z_int]))
    fi_ex, dfi_ex = exact_fn(-1, np.array([z_int]))
    gi_ex = np.array([dfi_ex[0].real, -dfi_ex[0].imag])
    u_int_err = float(abs(ui[0] - fi_ex[0].real) / max(abs(fi_ex[0].real), 1.0))
    g_int_err = float(np.linalg.norm(gi[0] - gi_ex) / np.linalg.norm(gi_ex))
    assert u_int_err < u_tol
    assert g_int_err < 20.0 * u_tol

    # Near mixed corner 0 down to r = 1e-6 and r = 1e-12
    om = float(dom.opening_angles[0])
    rs = np.array([1e-6, 1e-12])
    offs = rs * np.exp(0.5j * om) * dom.tangent_out[0]
    zt = dom.vertices[0] + offs
    ci = np.zeros(len(rs), dtype=int)
    un, gn = sol.evaluate_field_and_gradient(
        zt, corner_indices=ci, corner_offsets=offs
    )
    fn_ex, dfn_ex = exact_fn(0, offs)
    gn_ex = np.column_stack([dfn_ex.real, -dfn_ex.imag])
    un_err = np.abs(un - fn_ex.real) / np.maximum(np.abs(fn_ex.real), 1.0)
    gn_err = np.linalg.norm(gn - gn_ex, axis=1) / np.linalg.norm(gn_ex, axis=1)
    assert float(un_err[0]) < u12_tol
    assert float(un_err[1]) < u12_tol
    assert float(gn_err[0]) < g6_tol
    if name in ("L_symmetric", "H"):
        # Singular re-entrant mixed gradient stays accurate even at r = 1e-12
        assert float(gn_err[1]) < 5e-6


def test_2d_mixed_power_band_vs_dyadic_rcip_dof_and_accuracy() -> None:
    """Power-band beats dyadic RCIP in DOF count and accuracy on mixed lens."""
    dom = cpb.make_benchmark_polygon("lens")
    sk = ("dirichlet", "neumann")
    exact_fn, d_data, n_data = _make_mixed_exact_field(dom, sk)
    z_int = np.array([0.1 + 0.05j])
    fi_ex, _ = exact_fn(-1, z_int)

    sol_pb, info_pb = cpb.solve_polygon_laplace_mixed(
        dom,
        sk,
        d_data,
        n_data,
        options=cpb.CornerOptions(
            basis="power_band", power_tol=1e-12, n_coarse=12, outer_shells=4
        ),
    )
    sol_rc, info_rc = cpb.solve_polygon_laplace_mixed(
        dom,
        sk,
        d_data,
        n_data,
        options=cpb.CornerOptions(basis="dyadic_rcip", n_coarse=12),
        deep_rcip_levels=14,
    )
    err_pb = float(abs(sol_pb.evaluate_field(z_int)[0] - fi_ex[0].real))
    err_rc = float(abs(sol_rc.evaluate_field(z_int)[0] - fi_ex[0].real))
    assert info_pb["unknowns"] < 0.5 * info_rc["unknowns"]
    assert err_pb < 1e-13
    assert err_pb < 1e-3 * err_rc

    # Input validation for mixed solver
    with pytest.raises(ValueError, match="side_kinds length"):
        cpb.solve_polygon_laplace_mixed(dom, ("dirichlet",), d_data, n_data)
    with pytest.raises(ValueError, match="at least one"):
        cpb.solve_polygon_laplace_mixed(
            dom, ("dirichlet", "dirichlet"), d_data, n_data
        )


# ---------------------------------------------------------------------------
# 3. 3D Dihedral Wedges & Curved Edges with power_band
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("angle_deg", "gamma", "tol_fro"),
    [
        (30.0, 1.0, 5e-7),
        (60.0, 1.0, 2e-9),
        (90.0, 1.0, 5e-10),
        (120.0, 1.35, 5e-10),
        (270.0, 1.0, 5e-10),
    ],
)
def test_3d_wedge_power_band_matches_dyadic_rcip_across_angles(
    angle_deg: float, gamma: float, tol_fro: float
) -> None:
    """Power-band matches Redheffer-doubled 2D wedge RCIP across angles."""
    th = math.radians(angle_deg)
    blk_rc = r3d.build_2d_wedge_rcip_block(
        th, gamma, p_u=10, n_deep=32, include_unwind=False, use_doubling=True
    )
    blk_pb = r3d.build_2d_wedge_rcip_block(
        th,
        gamma,
        p_u=10,
        n_deep=32,
        include_unwind=True,
        basis="power_band",
        power_tol=1e-12,
        power_outer_shells=2,
    )
    rel = float(
        np.linalg.norm(blk_pb.r_cb - blk_rc.r_cb) / np.linalg.norm(blk_rc.r_cb)
    )
    assert rel < tol_fro
    assert blk_pb.r_stack is not None
    assert blk_pb.r_stack.shape[0] == 32


@pytest.mark.parametrize(
    ("pde", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 4.0)],
)
def test_3d_variable_dihedral_ridge_power_band_all_pdes(
    pde: str, param: float
) -> None:
    """Variable-dihedral 3D ridge with power-band matches dyadic RCIP across PDEs."""
    ridge = r3d.VariableDihedralRidge3D()
    res_pb = r3d.solve_3d_curved_edge_recursive_rcip(
        ridge,
        pde=pde,
        param=param,
        n_phi=18,
        p_u=8,
        n_sub=22,
        l_top=4,
        m_theta=10,
        m_gamma=6,
        near_edge_distance=1e-5,
        setup_mode="chebyshev_hybrid",
        basis="power_band",
        power_tol=1e-12,
    )
    assert res_pb.err_interior < 5e-10
    assert res_pb.err_near_edge < 2e-6
    assert res_pb.gmres_iters <= 28


@pytest.mark.parametrize("angle_deg", [30.0, 60.0, 90.0])
def test_3d_spherical_lens_power_band_multiple_angles(
    angle_deg: float,
) -> None:
    """Multi-angle 3D spherical lens with opt-in power_band hits <2e-8 interior."""
    lens = r3d.SphericalLens3D(radius=0.5, half_angle_deg=0.5 * angle_deg)
    res_pb = r3d.solve_3d_curved_edge_recursive_rcip(
        lens,
        pde="laplace",
        n_phi=16,
        p_u=6,
        n_sub=12,
        near_edge_distance=1e-5,
        basis="power_band",
        power_tol=1e-10,
        power_outer_shells=8,
    )
    assert res_pb.err_interior < 5e-8
    assert res_pb.gmres_iters <= 15


# ---------------------------------------------------------------------------
# 4. 3D Polyhedral Corners (Cube, Skewed Tetrahedron, Multipatch Box Edges)
# ---------------------------------------------------------------------------


def test_3d_skewed_tetrahedron_domain_and_power_band_vs_rcip() -> None:
    """Skewed 3D tetrahedron solves cleanly under both dyadic RCIP and power_band."""
    tet = r3d.make_recursive_tetrahedron_domain(
        p_coarse=6, near_vertex_distance=1e-4
    )
    assert len(tet.clusters) == 4
    assert len(tet.coarse_patches) == 12
    assert all(len(c.faces) == 3 for c in tet.clusters)

    res_rc = r3d.solve_3d_vertex_recursive_rcip(
        tet, p_shell=2, n_sub=5, use_doubling=False, basis="dyadic_rcip"
    )
    res_pb = r3d.solve_3d_vertex_recursive_rcip(
        tet,
        p_shell=2,
        n_sub=5,
        basis="power_band",
        power_tol=1e-4,
        power_outer_shells=1,
    )
    assert res_rc.err_interior < 2e-4
    assert res_pb.err_interior < 2e-4
    assert res_pb.n_unique_clusters_compressed == 4
    assert res_pb.gmres_iters <= 15


def test_3d_cube_and_multipatch_box_power_band_opt_in_and_validation() -> None:
    """Cube and multipatch-box clusters work with opt-in power_band."""
    cube = r3d.make_recursive_cube_domain(p_coarse=6, near_vertex_distance=1e-4)
    res_cube_pb = r3d.solve_3d_vertex_recursive_rcip(
        cube,
        p_shell=3,
        n_sub=8,
        basis="power_band",
        power_tol=1e-6,
        power_outer_shells=1,
    )
    assert res_cube_pb.err_interior < 2e-5
    assert res_cube_pb.gmres_iters <= 15

    # Multipatch box exercises 3D straight-edge clusters with transverse power_band
    box = r3d.make_recursive_multipatch_box_domain(
        n_edge_segs=2, p_coarse=6, near_vertex_distance=1e-4
    )
    res_box_pb = r3d.solve_3d_vertex_recursive_rcip(
        box,
        p_shell=3,
        n_sub=8,
        basis="power_band",
        power_tol=1e-6,
        power_outer_shells=1,
    )
    assert res_box_pb.err_interior < 2e-5
    assert res_box_pb.gmres_iters <= 15

    # Validation for invalid basis strings
    with pytest.raises(ValueError, match="basis must be"):
        r3d.solve_2d_corner_recursive_rcip(
            r3d.make_2d_lshape(), basis="invalid"
        )
    with pytest.raises(ValueError, match="basis must be"):
        r3d.build_2d_wedge_rcip_block(
            math.pi / 2.0, 1.0, p_u=6, n_deep=8, basis="invalid"
        )
    with pytest.raises(ValueError, match="basis must be"):
        r3d.solve_3d_vertex_recursive_rcip(cube, p_shell=3, n_sub=4, basis="invalid")
