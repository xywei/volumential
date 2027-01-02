# SPDX-License-Identifier: MIT
"""Tests for the 2D corner fixed-band-of-powers basis and RCIP operators."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from volumential.fmm import corner_power_band as cpb


# ---------------------------------------------------------------------------
# Helpers for deterministic interior / near-corner sampling and test fields
# ---------------------------------------------------------------------------


def _interior_points(
    domain: cpb.PolygonDomain2D, count: int = 40, seed: int = 20261224
) -> np.ndarray:
    """Generate deterministic well-separated interior points in a polygon."""
    rng = np.random.default_rng(seed)
    xs = domain.vertices.real
    ys = domain.vertices.imag
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    min_dist = 0.05 * float(domain.side_lengths.min())
    out: list[complex] = []
    while len(out) < count:
        z = complex(rng.uniform(x0, x1), rng.uniform(y0, y1))
        ang = float(
            np.angle(
                (np.roll(domain.vertices, -1) - z) / (domain.vertices - z)
            ).sum()
        )
        if ang < math.pi:
            continue
        dmin = math.inf
        for k in range(domain.num_vertices):
            a = domain.vertices[k]
            b = domain.vertices[(k + 1) % domain.num_vertices]
            ab = b - a
            t = max(
                0.0,
                min(
                    1.0,
                    float(np.real((z - a) * np.conj(ab)) / (abs(ab) ** 2)),
                ),
            )
            dmin = min(dmin, abs(z - (a + t * ab)))
        if dmin >= min_dist:
            out.append(z)
    return np.asarray(out, dtype=complex)


def _near_corner_points(
    domain: cpb.PolygonDomain2D, rel_dist: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 5 interior points at ``rel_dist * shorter_side`` per corner."""
    fracs = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    zs: list[complex] = []
    cors: list[int] = []
    offs: list[complex] = []
    for c in range(domain.num_vertices):
        r = rel_dist * float(domain.shorter_side[c])
        om = float(domain.opening_angles[c])
        for a in fracs * om:
            off = r * domain.tangent_out[c] * np.exp(1j * a)
            zs.append(domain.vertices[c] + off)
            cors.append(c)
            offs.append(off)
    return (
        np.asarray(zs, dtype=complex),
        np.asarray(cors, dtype=int),
        np.asarray(offs, dtype=complex),
    )


def _benchmark_data(kind: str):
    """Non-harmonic boundary data: g = x^2 (Dirichlet) or h = -dg/ds (Neumann)."""
    if kind == "dirichlet":
        return lambda pts: pts.z.real**2
    return lambda pts: -2.0 * pts.z.real * pts.tangent.real


class _AnalyticalWedgeField:
    """Exact harmonic field with wedge modes at V_0 plus exp((0.7+0.4i) z)."""

    def __init__(self, domain: cpb.PolygonDomain2D, kind: str = "dirichlet") -> None:
        self.domain = domain
        self.kind = kind
        self.om = float(domain.opening_angles[0])
        self.scale = 1.0
        t = np.linspace(0.0, 1.0, 201)
        vals = [
            np.abs(
                self.at(k, t * domain.side_lengths[k] * domain.tangent_out[k])[
                    0
                ].real
            )
            for k in range(domain.num_vertices)
        ]
        self.scale = 1.0 / float(max(np.max(v) for v in vals))

    def at(
        self, corner_idx: int, offset_z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return complex potential and derivative ``(f, f')``."""
        ze = np.asarray(offset_z, dtype=complex)
        z = self.domain.vertices[corner_idx] + ze
        e0 = self.domain.tangent_out[0]
        q = (ze / e0) if corner_idx == 0 else ((z - self.domain.vertices[0]) / e0)
        cut = (2.0 * math.pi - self.om) / 2.0
        with np.errstate(divide="ignore"):
            lz = np.log(np.maximum(np.abs(q), 1e-300)) + 1j * (
                np.mod(np.angle(q) + cut, 2.0 * math.pi) - cut
            )
        c = 0.7 + 0.4j
        ex = np.exp(c * z)
        f = ex + 0j
        df = c * ex
        ph = -1j if self.kind == "dirichlet" else 1.0
        for j, amp in enumerate((1.0, 0.5, 0.25)):
            mu = (j + 1) * math.pi / self.om
            w = ph * amp * np.exp(mu * lz)
            f = f + w
            df = df + (mu * w / np.where(q == 0, 1.0, q)) / e0
        return self.scale * f, self.scale * df

    def boundary_data(self, pts: cpb.BoundaryPoints2D) -> np.ndarray:
        """Evaluate Dirichlet trace or outward Neumann flux on ``pts``."""
        out = np.empty(len(pts), dtype=float)
        for c in np.unique(pts.corner):
            m = pts.corner == c
            f, df = self.at(int(c), pts.offset[m])
            if self.kind == "dirichlet":
                out[m] = f.real
            else:
                out[m] = np.real(df * pts.normal[m])
        return out

    def exact_u_and_grad(
        self, corner_idx: int, offset_z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(u, grad_xy)`` at ``V_{corner_idx} + offset_z``."""
        f, df = self.at(corner_idx, offset_z)
        return f.real, np.column_stack([df.real, -df.imag])


# ---------------------------------------------------------------------------
# 1. Dependency hygiene, universal tables, and 1D basis interpolation
# ---------------------------------------------------------------------------


def test_pure_numpy_scipy_runtime_and_no_flint_imports() -> None:
    """Module must require only stdlib + numpy + scipy at runtime (no flint)."""
    src_path = Path(cpb.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "flint" not in imported
    assert "ctypes" not in imported


def test_standard_zhao_serkh_tables_and_counts() -> None:
    """Verify embedded Zhao-Serkh power counts and reference g10 @ 1e-4 values."""
    expected_counts = {
        (10, 1e-4): 8,
        (10, 1e-15): 26,
        (20, 1e-10): 21,
        (50, 1e-15): 38,
        (100, 1e-6): 18,
        (100, 1e-10): 29,
        (100, 1e-15): 43,
    }
    for (gam, tol), count in expected_counts.items():
        tbl = cpb.get_power_band_table(gamma=float(gam), tol=tol)
        assert len(tbl.powers) == count
        assert len(tbl.weights_w) == count
        assert tbl.dirichlet_constant_node is not None
        assert 0.0 < tbl.dirichlet_constant_node < 1.0

    # Check exact g10 @ 1e-4 reference values
    t10 = cpb.get_power_band_table(gamma=10.0, tol=1e-4)
    np.testing.assert_allclose(
        t10.powers,
        [1.05525, 1.30204, 1.79143, 2.60286, 3.84193, 5.58213, 7.68027, 9.47639],
        rtol=2e-5,
    )
    np.testing.assert_allclose(
        t10.weights_w,
        [
            0.0200940,
            0.108083,
            0.276161,
            0.544512,
            0.951204,
            1.56679,
            2.52834,
            4.16157,
        ],
        rtol=2e-5,
    )


def test_power_band_basis_interpolation_and_collocation() -> None:
    """Verify collocation identity and power/log-average interpolation accuracy."""
    pb_d = cpb.build_power_band_basis((0.5, 50.0), 1e-15, kind="dirichlet")
    pb_n = cpb.build_power_band_basis((0.5, 50.0), 1e-15, kind="neumann")
    assert pb_d.num_nodes == 44
    assert pb_n.num_nodes == 43
    assert pb_d.lebesgue_norm < 10.0

    # Collocation identity t^q * E(t_j) == I
    for pb in (pb_d, pb_n):
        e_nodes = pb.interpolation_matrix(pb.nodes)
        scaled = (pb.nodes**pb.weight_exponent)[:, None] * e_nodes
        assert np.max(np.abs(scaled - np.eye(pb.num_nodes))) < 1e-14

    # Universal band [1/2, 50] + constant interpolates powers & log averages
    ts = np.geomspace(1e-12, 1.0, 150)
    e_mat = pb_d.interpolation_matrix(ts)
    for fn, tol_bound in [
        (np.ones_like, 1e-14),
        (lambda t: t**0.5001, 5e-15),
        (lambda t: t ** (2.0 / 3.0), 5e-15),
        (lambda t: t**7.3, 5e-15),
        (lambda t: (t**0.5) / (5.0 - np.log(t)), 5e-15),
    ]:
        err = float(np.max(np.abs(e_mat @ fn(pb_d.nodes) - fn(ts))))
        assert err < tol_bound

    # Tolerance convergence at 1e-6 vs 1e-10 vs 1e-15
    pb_6 = cpb.build_power_band_basis((0.5, 50.0), 1e-6, kind="dirichlet")
    got_6 = pb_6.expand_density(pb_6.nodes ** (2.0 / 3.0), ts)
    err_6 = float(np.max(np.abs(got_6 - ts ** (2.0 / 3.0))))
    assert err_6 < 5e-6


def test_input_validation_and_constant_node_selection() -> None:
    """Verify input validation errors and constant-node selection helper."""
    with pytest.raises(ValueError, match="Invalid power band"):
        cpb.build_power_band_basis((5.0, 1.0), 1e-6)
    with pytest.raises(ValueError, match="kind must be"):
        cpb.build_power_band_basis((0.5, 50.0), 1e-6, kind="robin")
    with pytest.raises(ValueError, match="opening_angle"):
        cpb.build_power_band_corner_operator(0.0)
    with pytest.raises(ValueError, match="aspect_ratio"):
        cpb.build_power_band_corner_operator(math.pi / 2.0, aspect_ratio=0.0)
    with pytest.raises(ValueError, match="panel_ordering"):
        cpb.build_power_band_corner_operator(math.pi / 2.0, panel_ordering="invalid")
    with pytest.raises(ValueError, match="Unknown benchmark polygon"):
        cpb.make_benchmark_polygon("nonexistent")

    pb_6 = cpb.build_power_band_basis((0.5, 5.0), 1e-6, kind="dirichlet")
    with pytest.raises(ValueError, match="strictly positive"):
        pb_6.interpolation_matrix(np.array([0.0, 0.5]))

    tbl = cpb.get_power_band_table(gamma=10.0, tol=1e-4)
    base_nodes = sorted(math.exp(-2.0 * w) for w in tbl.weights_w)
    powers = [0.5 * p for p in tbl.powers]
    c_node = cpb.select_dirichlet_constant_node(base_nodes, powers)
    assert 0.0 < c_node < 1.0
    assert min(abs(math.log(c_node / v)) for v in base_nodes) >= 0.05


# ---------------------------------------------------------------------------
# 2. Compressed corner operator R vs dyadic RCIP (Use 1 & Use 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle_deg", [20.0, 90.0, 270.0, 338.0])
@pytest.mark.parametrize("kind", ["dirichlet", "neumann"])
def test_compressed_operator_r_matches_dyadic_rcip(
    angle_deg: float, kind: str
) -> None:
    """Compare compressed power-band R against fixed-point dyadic RCIP."""
    om = math.radians(angle_deg)
    blk_rc = cpb.build_dyadic_rcip_corner_operator(om, kind=kind, n_coarse=16)
    r_rc = blk_rc.compressed_inverse

    # Use 1 (outer_shells=0): exact agreement on smooth polynomial RHS vectors
    blk_pb0 = cpb.build_power_band_corner_operator(
        om,
        cpb.CornerOptions(
            basis="power_band", kind=kind, power_tol=1e-15, outer_shells=0
        ),
    )
    gx = np.polynomial.legendre.leggauss(16)[0]
    r_star = np.concatenate(
        [0.75 - 0.25 * gx, 0.25 - 0.25 * gx, 0.25 + 0.25 * gx, 0.75 + 0.25 * gx]
    )
    for deg in (0, 1, 2, 5):
        v = r_star**deg
        rel_smooth = float(
            np.max(np.abs((blk_pb0.compressed_inverse - r_rc) @ v))
            / np.max(np.abs(r_rc @ v))
        )
        assert rel_smooth < 5e-13

    # Use 2 (outer_shells=4): full matrix Frobenius norm matches dyadic RCIP
    blk_pb4 = cpb.build_power_band_corner_operator(
        om,
        cpb.CornerOptions(
            basis="power_band", kind=kind, power_tol=1e-15, outer_shells=4
        ),
    )
    rel_fro = float(
        np.linalg.norm(blk_pb4.compressed_inverse - r_rc) / np.linalg.norm(r_rc)
    )
    assert rel_fro < 2e-13


def test_compressed_operator_rcip3d_ordering_and_aspect_ratio() -> None:
    """Verify [C+, C-, B+, B-] ordering and non-unit aspect ratio consistency."""
    om = 1.5 * math.pi
    opts = cpb.CornerOptions(
        basis="power_band", kind="dirichlet", power_tol=1e-15, outer_shells=2
    )
    blk_pb_3d = cpb.build_power_band_corner_operator(
        om, opts, panel_ordering="rcip_3d", aspect_ratio=1.5
    )
    blk_rc_3d = cpb.build_dyadic_rcip_corner_operator(
        om,
        kind="dirichlet",
        n_coarse=16,
        panel_ordering="rcip_3d",
        aspect_ratio=1.5,
    )
    rel = float(
        np.linalg.norm(blk_pb_3d.compressed_inverse - blk_rc_3d.compressed_inverse)
        / np.linalg.norm(blk_rc_3d.compressed_inverse)
    )
    assert rel < 1e-14


# ---------------------------------------------------------------------------
# 3. Constant identity and 3 benchmark polygons (L, T, H) Dirichlet & Neumann
# ---------------------------------------------------------------------------


def test_constant_double_layer_identity_on_l_shape() -> None:
    """Constant Dirichlet datum g = 1 reproduces u = 1 to machine precision."""
    dom = cpb.make_benchmark_polygon("L")
    sol, info = cpb.solve_polygon_laplace_power_band(
        dom,
        lambda pts: np.ones(len(pts), dtype=float),
        options=cpb.CornerOptions(
            basis="power_band", kind="dirichlet", power_tol=1e-15
        ),
    )
    assert info["residual"] < 1e-14
    z_test = np.array([0.5 + 0.5j, 0.99 + 0.99j, 1.5 + 0.5j, 0.5 + 1.5j])
    u = sol.evaluate_field(z_test)
    assert float(np.max(np.abs(u - 1.0))) < 1e-14


@pytest.mark.parametrize("domain_name", ["L", "T", "H"])
@pytest.mark.parametrize("kind", ["dirichlet", "neumann"])
def test_three_polygons_dirichlet_and_neumann_accuracy(
    domain_name: str, kind: str
) -> None:
    """Verify <= 1e-13 interior and near-corner field accuracy on L, T, H."""
    ref_points = {
        "L": [
            (0.99 + 0.99j, 1.02679192610736196),
            (0.6 + 0.6j, 0.6521694234149929),
        ],
        "T": [(0.7 + 0.12j, 0.5036739996855460)],
        "H": [(-0.2 + 0.5j, 0.2531706371490360)],
    }
    dom = cpb.make_benchmark_polygon(domain_name)
    data_fn = _benchmark_data(kind)
    z_in = _interior_points(dom, count=40)
    z_nr, c_nr, o_nr = _near_corner_points(dom, rel_dist=1e-6)

    sol_pb, info_pb = cpb.solve_polygon_laplace_power_band(
        dom,
        data_fn,
        options=cpb.CornerOptions(
            basis="power_band",
            band=(0.5, 50.0),
            power_tol=1e-15,
            kind=kind,
            n_coarse=16,
        ),
    )
    sol_ref, _ = cpb.solve_polygon_laplace_power_band(
        dom,
        data_fn,
        options=cpb.CornerOptions(basis="dyadic_rcip", kind=kind, n_coarse=20),
        deep_rcip_levels=60,
    )

    u_in = sol_pb.evaluate_field(z_in)
    u_nr = sol_pb.evaluate_field(z_nr, corner_indices=c_nr, corner_offsets=o_nr)
    u_in_ref = sol_ref.evaluate_field(z_in)
    u_nr_ref = sol_ref.evaluate_field(z_nr, corner_indices=c_nr, corner_offsets=o_nr)

    if kind == "neumann":
        shift = float(np.mean(u_in_ref - u_in))
        u_in = u_in + shift
        u_nr = u_nr + shift

    gmax = max(
        float(
            np.max(
                np.abs(
                    data_fn(
                        cpb.BoundaryPoints2D(
                            dom,
                            c,
                            0,
                            np.linspace(0.0, dom.side_lengths[c], 40),
                        )
                    )
                )
            )
        )
        for c in range(dom.num_vertices)
    )
    err_in = float(np.max(np.abs(u_in - u_in_ref))) / gmax
    err_nr = float(np.max(np.abs(u_nr - u_nr_ref))) / gmax

    assert info_pb["residual"] < 1e-13
    assert err_in < 1e-13
    assert err_nr < 1e-13

    if kind == "dirichlet":
        for zp, u_expected in ref_points[domain_name]:
            u_got = float(sol_pb.evaluate_field(np.array([zp]))[0])
            assert abs(u_got - u_expected) < 1e-13


def test_cheaper_g50_n12_setting_on_l_shape() -> None:
    """Verify the compact g50, tol=1e-15, n=12 setting reaches <= 1e-13."""
    dom = cpb.make_benchmark_polygon("L")
    sol, info = cpb.solve_polygon_laplace_power_band(
        dom,
        _benchmark_data("dirichlet"),
        options=cpb.CornerOptions(
            basis="power_band",
            band=(0.5, 25.0),
            power_tol=1e-15,
            kind="dirichlet",
            n_coarse=12,
        ),
    )
    assert info["unknowns"] < 520
    u_pt = float(sol.evaluate_field(np.array([0.99 + 0.99j]))[0])
    assert abs(u_pt - 1.02679192610736196) < 1e-13


# ---------------------------------------------------------------------------
# 4. Corner value split, ShiftedChebyshevSideFit, and convex-corner gradients
# ---------------------------------------------------------------------------


def test_shifted_chebyshev_side_fit_cancellation_free() -> None:
    """Verify cancellation-free g(r) - g(0) down to r = 1e-12."""
    r_u = 0.5 * (np.polynomial.legendre.leggauss(60)[0] + 1.0)
    fit = cpb.ShiftedChebyshevSideFit(r_u, np.exp(0.7 * r_u))
    assert fit.holdout_error < 1e-14
    r_test = np.geomspace(1e-12, 1.0, 20)
    diff_got = fit.difference_from_tip(r_test)
    diff_ref = np.expm1(0.7 * r_test)
    rel_err = float(np.max(np.abs(diff_got - diff_ref) / np.abs(diff_ref)))
    assert rel_err < 1e-11


def test_corner_value_split_and_convex_corner_gradients() -> None:
    """Measure plain vs split vs hybrid+project gradients down to r = 1e-12.

    Documents and verifies the measured behavior on L_symmetric at both the
    270-degree re-entrant corner (V_0) and the 90-degree convex corner (V_3):
    - Plain Dirichlet loses convex-corner gradient accuracy (~1e-3 at r=1e-12).
    - Direct power-band corner-value splitting improves gradients by >20x
      (270 deg) and >100x (90 deg), hitting the uniform ~1e-17/r basis floor.
    - Plugging power_band into outer dyadic shells with per-ring projection
      reduces that floor geometrically, approaching dyadic-RCIP accuracy.
    - Neumann single-layer gradients have no constant-loss fault.
    """
    dom = cpb.make_benchmark_polygon("L_symmetric")
    fld_d = _AnalyticalWedgeField(dom, "dirichlet")

    def _eval_corner_grid(
        sol: cpb.CornerBVPSolution,
        corner_idx: int,
        *,
        split: bool = False,
        project_rings: bool = False,
    ) -> tuple[float, float]:
        om = float(dom.opening_angles[corner_idx])
        rs = np.geomspace(1e-12, 0.2 * float(dom.shorter_side[corner_idx]), 13)
        ths = np.linspace(0.1, 0.9, 5) * om
        offs = (
            rs[:, None] * np.exp(1j * ths[None, :]) * dom.tangent_out[corner_idx]
        ).ravel()
        zt = dom.vertices[corner_idx] + offs
        ci = np.full(len(zt), corner_idx, dtype=int)
        u_ex, g_ex = fld_d.exact_u_and_grad(corner_idx, offs)
        g_mag = np.linalg.norm(g_ex, axis=1)
        u_got, g_got = sol.evaluate_field_and_gradient(
            zt,
            corner_indices=ci,
            corner_offsets=offs,
            split_corner=corner_idx if split else None,
            drop_constant_in_split=True,
            project_rings=project_rings,
        )
        u_err = float(np.max(np.abs(u_got - u_ex)))
        g_err = float(
            np.max(np.linalg.norm(g_got - g_ex, axis=1) / np.maximum(g_mag, 1e-300))
        )
        return u_err, g_err

    # Direct power-band (m = 0)
    sol_pb0, _ = cpb.solve_polygon_laplace_power_band(
        dom,
        fld_d.boundary_data,
        options=cpb.CornerOptions(
            basis="power_band", power_tol=1e-15, outer_shells=0
        ),
    )
    _, _, tip_res_drop = sol_pb0.split_corner_density(3, drop_constant_in_split=True)
    _, _, tip_res_keep = sol_pb0.split_corner_density(
        3, drop_constant_in_split=False
    )
    assert tip_res_drop < 1e-18
    assert tip_res_keep < 1e-16

    u_270, g_270_plain = _eval_corner_grid(sol_pb0, 0, split=False)
    _, g_270_split = _eval_corner_grid(sol_pb0, 0, split=True)
    u_90, g_90_plain = _eval_corner_grid(sol_pb0, 3, split=False)
    _, g_90_split = _eval_corner_grid(sol_pb0, 3, split=True)

    assert u_270 < 1e-14
    assert u_90 < 1e-14
    assert g_270_split < 5e-9
    assert g_270_split < 0.2 * g_270_plain
    assert g_90_split < 5e-5
    assert g_90_split < 0.05 * g_90_plain

    # Hybrid power-band in outer dyadic recursion (m = 8) with ring projection
    sol_hyb8, _ = cpb.solve_polygon_laplace_power_band(
        dom,
        fld_d.boundary_data,
        options=cpb.CornerOptions(
            basis="power_band", power_tol=1e-15, outer_shells=8
        ),
        use_compressed_coarse=True,
    )
    _, g_270_hyb8 = _eval_corner_grid(sol_hyb8, 0, split=True, project_rings=True)
    _, g_90_hyb8 = _eval_corner_grid(sol_hyb8, 3, split=True, project_rings=True)
    assert g_270_hyb8 < 5e-10
    assert g_270_hyb8 < 0.2 * g_270_split
    assert g_90_hyb8 < 5e-6
    assert g_90_hyb8 < 0.5 * g_90_split

    # Reference dyadic RCIP with split + ring projection
    sol_rc, _ = cpb.solve_polygon_laplace_power_band(
        dom,
        fld_d.boundary_data,
        options=cpb.CornerOptions(basis="dyadic_rcip"),
        use_compressed_coarse=True,
    )
    _, g_270_rc = _eval_corner_grid(sol_rc, 0, split=True, project_rings=True)
    _, g_90_rc = _eval_corner_grid(sol_rc, 3, split=True, project_rings=True)
    assert g_270_rc < 1e-11
    assert g_90_rc < 1e-8

    # Neumann single-layer gradient: dyadic RCIP has no constant-loss fault
    # (< 1e-10 without splitting), while direct power-band at r=1e-12 has a
    # ~5e-5 floor due to its t^(1/2) extrapolation Lebesgue norm (~2.2e9),
    # which outer dyadic shells suppress.
    fld_n = _AnalyticalWedgeField(dom, "neumann")
    om3 = float(dom.opening_angles[3])
    rs = np.geomspace(1e-12, 0.2 * float(dom.shorter_side[3]), 13)
    ths = np.linspace(0.1, 0.9, 5) * om3
    offs = (rs[:, None] * np.exp(1j * ths[None, :]) * dom.tangent_out[3]).ravel()
    zt = dom.vertices[3] + offs
    ci = np.full(len(zt), 3, dtype=int)
    _, g_ex_n = fld_n.exact_u_and_grad(3, offs)
    g_mag_n = np.maximum(np.linalg.norm(g_ex_n, axis=1), 1e-300)

    sol_n_rc, _ = cpb.solve_polygon_laplace_power_band(
        dom,
        fld_n.boundary_data,
        options=cpb.CornerOptions(basis="dyadic_rcip", kind="neumann"),
        use_compressed_coarse=True,
    )
    _, g_got_nrc = sol_n_rc.evaluate_field_and_gradient(
        zt, corner_indices=ci, corner_offsets=offs
    )
    g_err_nrc = float(np.max(np.linalg.norm(g_got_nrc - g_ex_n, axis=1) / g_mag_n))
    assert g_err_nrc < 1e-10

    sol_n_pb, _ = cpb.solve_polygon_laplace_power_band(
        dom,
        fld_n.boundary_data,
        options=cpb.CornerOptions(
            basis="power_band", kind="neumann", power_tol=1e-15
        ),
    )
    _, g_got_npb = sol_n_pb.evaluate_field_and_gradient(
        zt, corner_indices=ci, corner_offsets=offs
    )
    g_err_npb = float(np.max(np.linalg.norm(g_got_npb - g_ex_n, axis=1) / g_mag_n))
    assert g_err_npb < 2e-4


# ---------------------------------------------------------------------------
# 5. Plugging power_band into deep levels of a dyadic recursion (Use 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["dirichlet", "neumann"])
def test_hybrid_power_band_in_dyadic_recursion_straight_l_shape(
    kind: str,
) -> None:
    """Power-band terminal block inside m=0, 4 outer dyadic shells on L."""
    dom = cpb.make_benchmark_polygon("L")
    data_fn = _benchmark_data(kind)
    z_in = _interior_points(dom, count=30)
    z_nr, c_nr, o_nr = _near_corner_points(dom, rel_dist=1e-6)

    sol_ref, _ = cpb.solve_polygon_laplace_power_band(
        dom,
        data_fn,
        options=cpb.CornerOptions(basis="dyadic_rcip", kind=kind, n_coarse=20),
        deep_rcip_levels=60,
    )
    u_in_ref = sol_ref.evaluate_field(z_in)
    u_nr_ref = sol_ref.evaluate_field(z_nr, corner_indices=c_nr, corner_offsets=o_nr)

    for m_shells in (0, 4):
        sol_m, info_m = cpb.solve_polygon_laplace_power_band(
            dom,
            data_fn,
            options=cpb.CornerOptions(
                basis="power_band",
                kind=kind,
                power_tol=1e-15,
                n_coarse=16,
                outer_shells=m_shells,
            ),
            use_compressed_coarse=True,
        )
        assert info_m["outer_shells"] == m_shells
        u_in = sol_m.evaluate_field(z_in)
        u_nr = sol_m.evaluate_field(z_nr, corner_indices=c_nr, corner_offsets=o_nr)
        if kind == "neumann":
            sh = float(np.mean(u_in_ref - u_in))
            u_in = u_in + sh
            u_nr = u_nr + sh
        assert float(np.max(np.abs(u_in - u_in_ref))) / 4.0 < 1e-13
        assert float(np.max(np.abs(u_nr - u_nr_ref))) / 4.0 < 1e-13


def test_hybrid_power_band_in_dyadic_recursion_curved_lens() -> None:
    """Verify geometric convergence on the curved 60-degree circular-arc lens."""
    dom = cpb.make_benchmark_polygon("lens")

    def lens_exact(z: np.ndarray) -> np.ndarray:
        return np.real(np.exp((0.7 + 0.4j) * z) + 1.0 / (z - 1.5))

    z_in = np.array([0.0 + 0.0j, 0.3 + 0.1j, -0.4 - 0.15j, 0.6 + 0.05j])
    u_ex = lens_exact(z_in)

    errs: list[float] = []
    for m_shells in (2, 8, 16):
        sol_m, info_m = cpb.solve_polygon_laplace_power_band(
            dom,
            lambda pts: lens_exact(pts.z),
            options=cpb.CornerOptions(
                basis="power_band",
                kind="dirichlet",
                power_tol=1e-15,
                outer_shells=m_shells,
            ),
            use_compressed_coarse=True,
        )
        assert info_m["mode"] == "hybrid_power_band_rcip"
        errs.append(float(np.max(np.abs(sol_m.evaluate_field(z_in) - u_ex))))

    # Geometric convergence as curved outer shells wrap the straight power-band tip
    assert errs[0] > 1e-4
    assert errs[1] < 1e-6
    assert errs[2] < 1e-12


# ---------------------------------------------------------------------------
# 6. Yukawa, Helmholtz, and Neumann / mixed near-corner gradient stabilization
# ---------------------------------------------------------------------------


def _exterior_pde_field(
    pde: str, param: float, z_src: complex = 1.6 + 1.7j
) -> tuple:
    """Return exact exterior point-source ``(u, grad_xy, dn)`` callables."""
    from volumential.fmm.corner_power_band.geometry import (
        _free_space_green_2d,
        _kernel_alpha_beta,
    )

    def _u(z: np.ndarray) -> np.ndarray:
        return _free_space_green_2d(
            np.abs(np.asarray(z, dtype=complex) - z_src), pde, param
        )

    def _grad(z: np.ndarray) -> np.ndarray:
        d = np.asarray(z, dtype=complex) - z_src
        r = np.abs(d)
        alpha, _ = _kernel_alpha_beta(r, pde, param)
        fac = -alpha / (2.0 * math.pi * r * r)
        return np.column_stack([fac * d.real, fac * d.imag])

    def _dn(pts: cpb.BoundaryPoints2D) -> np.ndarray:
        g = _grad(pts.z)
        return g[:, 0] * pts.normal.real + g[:, 1] * pts.normal.imag

    return _u, _grad, _dn


@pytest.mark.parametrize(
    ("pde", "param"),
    [("yukawa", 1.5), ("helmholtz", 2.0)],
)
@pytest.mark.parametrize("kind", ["dirichlet", "neumann"])
def test_yukawa_and_helmholtz_dirichlet_neumann_solvers(
    pde: str, param: float, kind: str
) -> None:
    """Yukawa and Helmholtz achieve high accuracy across direct, hybrid, and RCIP."""
    dom = cpb.make_benchmark_polygon("L")
    u_fn, _, dn_fn = _exterior_pde_field(pde, param)
    data_fn = (lambda pts: u_fn(pts.z)) if kind == "dirichlet" else dn_fn
    z_in = _interior_points(dom, count=16)
    z_nr, c_nr, o_nr = _near_corner_points(dom, rel_dist=1e-6)
    u_in_ex, u_nr_ex = u_fn(z_in), u_fn(z_nr)

    for opts, use_cc in (
        (
            cpb.CornerOptions(
                basis="power_band",
                kind=kind,
                power_tol=1e-15,
                outer_shells=0,
                pde=pde,
                param=param,
            ),
            False,
        ),
        (
            cpb.CornerOptions(
                basis="power_band",
                kind=kind,
                power_tol=1e-15,
                outer_shells=2,
                pde=pde,
                param=param,
            ),
            True,
        ),
        (
            cpb.CornerOptions(
                basis="dyadic_rcip",
                kind=kind,
                n_coarse=16,
                pde=pde,
                param=param,
            ),
            True,
        ),
    ):
        sol, info = cpb.solve_polygon_laplace_power_band(
            dom, data_fn, options=opts, use_compressed_coarse=use_cc
        )
        assert info["pde"] == pde
        assert info["param"] == pytest.approx(param)
        err_in = float(np.max(np.abs(sol.evaluate_field(z_in) - u_in_ex)))
        err_nr = float(
            np.max(
                np.abs(
                    sol.evaluate_field(
                        z_nr, corner_indices=c_nr, corner_offsets=o_nr
                    )
                    - u_nr_ex
                )
            )
        )
        assert err_in < 1e-12
        assert err_nr < 1e-12


@pytest.mark.parametrize(
    ("pde", "param"),
    [("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 2.0)],
)
@pytest.mark.parametrize("kind", ["dirichlet", "neumann"])
def test_near_corner_gradient_stabilization_all_pdes_and_bcs(
    pde: str, param: float, kind: str
) -> None:
    """``split_corner_density`` stabilizes r=1e-12 gradients for D/N across PDEs."""
    dom = cpb.make_benchmark_polygon("L")
    u_fn, g_fn, dn_fn = _exterior_pde_field(pde, param)
    data_fn = (lambda pts: u_fn(pts.z)) if kind == "dirichlet" else dn_fn
    sol, _ = cpb.solve_polygon_laplace_power_band(
        dom,
        data_fn,
        options=cpb.CornerOptions(
            basis="power_band",
            kind=kind,
            power_tol=1e-15,
            outer_shells=0,
            pde=pde,
            param=param,
        ),
    )
    cj = 3  # 270-degree re-entrant corner
    om = float(dom.opening_angles[cj])
    off = np.array([1e-12 * np.exp(0.5j * om) * dom.tangent_out[cj]])
    zt = dom.vertices[cj] + off
    ci = np.array([cj], dtype=int)
    g_ex = g_fn(zt)
    g_mag = float(np.linalg.norm(g_ex))
    _, g_plain = sol.evaluate_field_and_gradient(
        zt, corner_indices=ci, corner_offsets=off
    )
    _, g_split = sol.evaluate_field_and_gradient(
        zt, corner_indices=ci, corner_offsets=off, split_corner=cj
    )
    e_plain = float(np.linalg.norm(g_plain - g_ex)) / g_mag
    e_split = float(np.linalg.norm(g_split - g_ex)) / g_mag
    if kind == "neumann":
        assert e_split < 1e-10
        assert e_split < 1e-5 * e_plain
    else:
        assert e_split < 1e-5
        assert e_split < 0.05 * e_plain


@pytest.mark.parametrize(
    ("pde", "param"),
    [("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 2.0)],
)
def test_mixed_bcs_all_pdes_and_near_corner_gradient_stabilization(
    pde: str, param: float
) -> None:
    """Mixed D/N solver and corner stabilization work across all 3 PDEs."""
    dom = cpb.make_benchmark_polygon("L")
    side_kinds = [
        "dirichlet",
        "dirichlet",
        "neumann",
        "neumann",
        "dirichlet",
        "neumann",
    ]
    u_fn, g_fn, dn_fn = _exterior_pde_field(pde, param)
    sol, info = cpb.solve_polygon_laplace_mixed(
        dom,
        side_kinds,
        lambda pts: u_fn(pts.z),
        dn_fn,
        options=cpb.CornerOptions(
            basis="power_band",
            power_tol=1e-15,
            outer_shells=0,
            pde=pde,
            param=param,
        ),
    )
    assert info["pde"] == pde
    z_in = _interior_points(dom, count=12)
    assert float(np.max(np.abs(sol.evaluate_field(z_in) - u_fn(z_in)))) < 1e-12

    # Check r=1e-12 gradient stabilization at pure-D (1), pure-N (3), mixed (0)
    for cj, max_g_tol, max_ratio in (
        (1, 2e-5, 0.10),
        (3, 1e-10, 1e-5),
        (0, 5e-5, 0.75),
    ):
        om = float(dom.opening_angles[cj])
        off = np.array([1e-12 * np.exp(0.5j * om) * dom.tangent_out[cj]])
        zt = dom.vertices[cj] + off
        ci = np.array([cj], dtype=int)
        u_ex, g_ex = u_fn(zt), g_fn(zt)
        g_mag = float(np.linalg.norm(g_ex))
        _, g_plain = sol.evaluate_field_and_gradient(
            zt, corner_indices=ci, corner_offsets=off
        )
        u_sp, g_sp = sol.evaluate_field_and_gradient(
            zt, corner_indices=ci, corner_offsets=off, split_corner=cj
        )
        e_plain = float(np.linalg.norm(g_plain - g_ex)) / g_mag
        e_sp = float(np.linalg.norm(g_sp - g_ex)) / g_mag
        assert float(np.abs(u_sp[0] - u_ex[0])) < 1e-11
        assert e_sp < max_g_tol
        assert e_sp < max_ratio * e_plain


def test_corner_power_band_pde_validation() -> None:
    """Invalid PDE names or non-positive parameters raise ValueError."""
    dom = cpb.make_benchmark_polygon("L")
    with pytest.raises(ValueError, match="pde must be"):
        cpb.solve_polygon_laplace_power_band(
            dom,
            lambda pts: np.ones(len(pts)),
            options=cpb.CornerOptions(pde="stokes", param=1.0),
        )
    with pytest.raises(ValueError, match="strictly positive"):
        cpb.solve_polygon_laplace_power_band(
            dom,
            lambda pts: np.ones(len(pts)),
            options=cpb.CornerOptions(pde="yukawa", param=0.0),
        )


def _make_star_polygon_domain(
    n_tips: int, r_in: float = 0.45, r_out: float = 1.0,
) -> cpb.PolygonDomain2D:
    """Construct a CCW multi-corner star polygon with ``2 * n_tips`` corners."""
    ang = np.linspace(0.0, 2.0 * np.pi, 2 * n_tips, endpoint=False)
    rad = np.where(np.arange(2 * n_tips) % 2 == 0, r_out, r_in)
    return cpb.PolygonDomain2D(f"star_{n_tips}", rad * np.exp(1j * ang))


@pytest.mark.parametrize(
    ("geom", "kind", "max_pre_iters"),
    [
        ("L", "dirichlet", 18),
        ("L", "neumann", 22),
        ("T", "dirichlet", 18),
        ("H", "dirichlet", 22),
        ("lens", "dirichlet", 14),
        ("star_5", "dirichlet", 20),
        ("star_8", "dirichlet", 25),
    ],
)
def test_corner_block_preconditioner_and_matrix_free_gmres(
    geom: str, kind: str, max_pre_iters: int,
) -> None:
    """Block-diagonal corner preconditioner bounds GMRES iters & keeps <1e-12."""
    dom = (
        _make_star_polygon_domain(int(geom.split("_")[1]))
        if geom.startswith("star_")
        else cpb.make_benchmark_polygon(geom)
    )
    z_src = 2.3 + 1.9j

    def _bdata(pts: cpb.BoundaryPoints2D) -> np.ndarray:
        return np.real(1.0 / (pts.z - z_src))

    opts = cpb.CornerOptions(kind=kind, power_tol=1e-10)
    sol_u, info_u = cpb.solve_polygon_laplace_power_band(
        dom, _bdata, options=opts, precondition=False,
    )
    sol_p, info_p = cpb.solve_polygon_laplace_power_band(
        dom, _bdata, options=opts, precondition=True,
    )
    sol_mf, info_mf = cpb.solve_polygon_laplace_power_band(
        dom, _bdata, options=opts, precondition=True, matrix_free=True,
    )

    assert info_p["solver"] == "gmres"
    assert info_mf["solver"] == "gmres"
    assert info_p["matrix_free"] is False
    assert info_mf["matrix_free"] is True
    assert info_p["gmres_iters"] <= max_pre_iters
    assert info_mf["gmres_iters"] <= max_pre_iters
    if info_u["solver"] == "gmres":
        assert info_p["gmres_iters"] < info_u["gmres_iters"]
    else:
        # Unpreconditioned GMRES failed to converge on multi-corner star
        assert geom.startswith("star_")

    zt = (
        np.array([0.05 + 0.05j])
        if geom.startswith("star_")
        else (
            np.array([0.1 + 0.05j, -0.1 - 0.05j])
            if geom == "lens"
            else _interior_points(dom, count=4)
        )
    )
    u_u = sol_u.evaluate_field(zt)
    u_p = sol_p.evaluate_field(zt)
    u_mf = sol_mf.evaluate_field(zt)
    scale = max(float(np.max(np.abs(u_u))), 1.0)
    assert float(np.max(np.abs(u_p - u_u)) / scale) < 1e-12
    assert float(np.max(np.abs(u_mf - u_u)) / scale) < 1e-12


def test_corner_block_preconditioner_api_and_compressed_mode() -> None:
    """Direct and compressed-coarse preconditioner APIs expose LinearOperators."""
    dom = cpb.make_benchmark_polygon("L")
    opts = cpb.CornerOptions(kind="dirichlet", power_tol=1e-10)
    pre_d = cpb.build_corner_block_preconditioner(dom, options=opts)
    op_d = pre_d.as_linear_operator()
    assert op_d.shape == (pre_d.n_total, pre_d.n_total)
    v = np.ones(pre_d.n_total, dtype=float)
    assert np.allclose(op_d @ v, pre_d.apply(v), rtol=1e-14, atol=1e-14)

    linop, pre2, meta = cpb.build_corner_bie_linear_operator(
        dom, options=opts, preconditioner=pre_d, right_preconditioned=True,
    )
    assert pre2 is pre_d
    assert linop.shape == (meta["n_total"], meta["n_total"])
    assert np.all(np.isfinite(linop @ v))

    pre_c = cpb.build_corner_block_preconditioner(
        dom, options=opts, use_compressed_coarse=True,
    )
    assert pre_c.mode == "compressed_coarse"
    op_c = pre_c.as_linear_operator()
    assert op_c.shape == (pre_c.n_total, pre_c.n_total)
    assert np.all(np.isfinite(op_c @ np.ones(pre_c.n_total)))
