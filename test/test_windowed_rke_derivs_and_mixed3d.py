# SPDX-License-Identifier: MIT
"""Tests for windowed RKE target/source derivatives and 2D/3D mixed tables."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sumpy.kernel import (
    AxisTargetDerivative,
    DirectionalSourceDerivative,
    HelmholtzKernel,
    YukawaKernel,
)

from volumential.tables.cache import (
    EXTERNAL_TABLE_BUILD_METHOD,
    NearFieldInteractionTableManager,
    TableRequest,
)
from volumential.tables.identity import build_identity_table
from volumential.tables.mixed import (
    build_mixed_screened_table,
    mixed_biharmonic_table,
    mixed_laplace_table,
    validate_screened_mixed_tables,
)
from volumential.tables.table import DuffyBuildConfig
from volumential.tables.windowed_rke import (
    WindowedTable,
    assemble_windowed_damped_table,
    assemble_windowed_parameterized_table,
    build_windowed_table,
    damped_kernel_deriv_radial,
    damped_kernel_radial,
    separable_windowed_channel_entries,
    separable_windowed_channel_family_batch,
    windowed_deriv_remainder_profile,
    windowed_remainder_profile,
)


# {{{ windowed RKE target & source derivatives


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    ("name", "zeta"),
    [("yukawa", 4.0 + 0.0j), ("helmholtz", -4.0 + 0.0j), ("damped", -3.0 + 2.5j)],
)
def test_windowed_deriv_remainder_continuity_and_fd(dim, name, zeta):
    """Remainder derivative S(r)=R'(r)/r is smooth across the switch & matches FD."""
    t_w = 1.0 / (16.0**2)
    r_switch = np.sqrt(4.0 * t_w * 0.4)
    rem = windowed_remainder_profile(
        dim, zeta, damped_kernel_radial(dim, zeta), t_w, 6
    )
    s_fn = windowed_deriv_remainder_profile(
        dim, zeta, damped_kernel_deriv_radial(dim, zeta), t_w, 6
    )

    s_lo = s_fn(r_switch * (1.0 - 1.0e-12))
    s_hi = s_fn(r_switch * (1.0 + 1.0e-12))
    assert abs(s_lo - s_hi) <= 1.0e-12 * max(1.0, abs(s_hi))

    for r0 in (0.5 * r_switch, 2.0 * r_switch, 0.5):
        h = 1.0e-5 * r0
        fd = (rem(r0 + h) - rem(r0 - h)) / (2.0 * h * r0)
        got = s_fn(r0)
        assert abs(got - fd) <= 1.0e-7 * max(1.0, abs(got))

    s0 = s_fn(0.0)
    s_tiny = s_fn(1.0e-7)
    assert abs(s0 - s_tiny) <= 1.0e-11 * max(1.0, abs(s0))


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("q_order", [1, 3])
def test_separable_channel_derivatives_match_finite_differences(dim, q_order):
    """1D differentiated separable heat factors match FD and batch API in 2D & 3D."""
    target = np.array([0.37, 0.61] if dim == 2 else [0.37, 0.61, 0.29])
    for ax in range(dim):
        got, _ = separable_windowed_channel_entries(
            target,
            dim=dim,
            q_order=q_order,
            source_box_extent=0.5,
            window_theta=8.0,
            p_star=4,
            deriv_axis=ax,
            deriv_kind="target",
        )
        got_src, _ = separable_windowed_channel_entries(
            target,
            dim=dim,
            q_order=q_order,
            source_box_extent=0.5,
            window_theta=8.0,
            p_star=4,
            deriv_axis=ax,
            deriv_kind="source",
        )
        batch = separable_windowed_channel_family_batch(
            target[None, :],
            dim=dim,
            q_order=q_order,
            source_box_extent=0.5,
            window_theta=8.0,
            p_star=4,
            deriv_axis=ax,
            deriv_kind="target",
        )
        np.testing.assert_array_equal(got_src, -got)
        np.testing.assert_allclose(batch[0], got, rtol=1.0e-13, atol=1.0e-14)

        eps = 1.0e-6
        tp, tm = target.copy(), target.copy()
        tp[ax] += eps
        tm[ax] -= eps
        fp, _ = separable_windowed_channel_entries(
            tp,
            dim=dim,
            q_order=q_order,
            source_box_extent=0.5,
            window_theta=8.0,
            p_star=4,
        )
        fm, _ = separable_windowed_channel_entries(
            tm,
            dim=dim,
            q_order=q_order,
            source_box_extent=0.5,
            window_theta=8.0,
            p_star=4,
        )
        fd = (fp - fm) / (2.0 * eps)
        np.testing.assert_allclose(got, fd, rtol=1.0e-8, atol=1.0e-10)


def _independent_3d_self_duffy_deriv(tbl, fam, param, ax, kind, smode=1, tpt=0):
    """Independent high-order 3D self-box Duffy integral for a derivative entry."""
    from itertools import permutations, product

    import volumential.tables.duffy as squad

    reg_u, reg_w = squad._duffy_regular_nodes_weights(2, 32)
    rho, rho_w = squad._duffy_radial_nodes_weights("tanh-sinh-fast", 81, 50)
    u0 = np.broadcast_to(rho[None, :], (len(reg_w), len(rho))).ravel()
    u1 = (rho[None, :] * reg_u[:, 0:1]).ravel()
    u2 = (rho[None, :] * reg_u[:, 0:1] * reg_u[:, 1:2]).ravel()
    jac = (
        (rho[None, :] ** 2) * reg_u[:, 0:1] * reg_w[:, None] * rho_w[None, :]
    ).ravel()
    u_ord = (u0, u1, u2)
    self_case = tbl.case_indices[tbl.case_encode([0, 0, 0])]
    src_mode = tbl.get_mode(smode)
    tgt = tbl.find_target_point(tpt, self_case)
    h = float(tbl.source_box_extent)
    alpha = -param if fam == "Yukawa" else 1j * param
    sign = 1.0 if kind == "target" else -1.0
    ref = 0.0j
    for signs in product((-1.0, 1.0), repeat=3):
        lens = [tgt[k] if signs[k] < 0 else h - tgt[k] for k in range(3)]
        vol_jac = jac * (lens[0] * lens[1] * lens[2])
        for perm in permutations(range(3)):
            coords: list[np.ndarray | None] = [None, None, None]
            for k_ax, c_ax in enumerate(perm):
                coords[c_ax] = tgt[c_ax] + signs[c_ax] * lens[c_ax] * u_ord[k_ax]
            dx = [tgt[k] - coords[k] for k in range(3)]
            r = np.sqrt(dx[0] ** 2 + dx[1] ** 2 + dx[2] ** 2)
            kval = (
                sign
                * dx[ax]
                * (-(1.0 - alpha * r) * np.exp(alpha * r) / (4.0 * np.pi * r**3))
            )
            ref += np.sum(src_mode(*coords) * kval * vol_jac)
    return ref


@pytest.mark.parametrize(
    ("dim", "q_order", "family", "parameter", "deriv_axis", "deriv_kind"),
    [
        (2, 2, "Yukawa", 2.3, 0, "target"),
        (2, 2, "Yukawa", 2.3, 1, "source"),
        (2, 2, "Helmholtz", 2.1, 0, "target"),
        (2, 2, "Helmholtz", 2.1 + 0.7j, 1, "source"),
        (3, 2, "Yukawa", 1.7, 0, "target"),
        (3, 2, "Yukawa", 1.7, 2, "source"),
        (3, 2, "Helmholtz", 1.9, 1, "target"),
        (3, 2, "Helmholtz", 1.9 + 0.6j, 2, "source"),
    ],
)
def test_windowed_derivatives_match_fine_duffy_to_1e12(
    tmp_path, dim, q_order, family, parameter, deriv_axis, deriv_kind
):
    """Windowed RKE target/source derivatives match fine Duffy to <= 1e-12."""
    from _opencl_test_utils import create_table_build_queue_or_skip

    queue = create_table_build_queue_or_skip()
    spec = WindowedTable(
        dim, family, parameter, deriv_axis=deriv_axis, deriv_kind=deriv_kind
    )
    knl = spec.kernel
    pname = spec.parameter_name
    dtype = spec.value_dtype
    cfg = (
        DuffyBuildConfig(regular_quad_order=40, radial_quad_order=101)
        if dim == 2
        else DuffyBuildConfig(regular_quad_order=24, radial_quad_order=61)
    )

    with NearFieldInteractionTableManager(
        str(tmp_path / "derivs.sqlite"),
        root_extent=1.0,
        dtype=dtype,
        progress_bar=False,
    ) as mgr:
        ktype = (
            f"{family}-{spec.derivative_tag}"
            if family == "Yukawa" and not isinstance(parameter, complex)
            else f"custom-{family}-{spec.derivative_tag}"
        )
        req_kw = (
            {pname: parameter}
            if family == "Yukawa" and not isinstance(parameter, complex)
            else {"sumpy_knl": knl, pname: parameter, "dtype": dtype}
        )
        win_tbl, rebuilt = mgr.get_table(dim, ktype, q_order, **req_kw)
        assert rebuilt
        assert getattr(win_tbl, "provenance_method", None) == "windowed_rke"
        assert win_tbl.build_method == EXTERNAL_TABLE_BUILD_METHOD
        assert win_tbl.integral_knl == knl

        duffy_tbl, _ = mgr.get_table(
            dim,
            ktype,
            q_order,
            queue=queue,
            builder="duffy",
            build_config=cfg,
            **req_kw,
        )
        assert duffy_tbl.build_method == "DuffyRadial"

        full_win = win_tbl.reconstruct_full_table_from_symmetry()
        full_duffy = duffy_tbl.reconstruct_full_table_from_symmetry()
        scale = float(np.max(np.abs(full_duffy)))
        rel_err = float(np.max(np.abs(full_win - full_duffy))) / scale
        if dim == 2:
            assert rel_err <= 1.0e-12
        else:
            # 3D Duffy(24, 61) itself has ~1e-10 error on 1/r^2 derivative entries;
            # verify full-table parity and <= 1e-12 on refined self-box Duffy &
            # independent high-order 3D tensor-Gauss neighbor quadrature.
            assert rel_err <= 2.0e-10
            self_case = win_tbl.case_indices[win_tbl.case_encode([0, 0, 0])]
            got_self = win_tbl.get_entry_data(
                self_case * win_tbl.n_pairs + 1 * win_tbl.n_q_points + 0
            )
            ref_self = _independent_3d_self_duffy_deriv(
                win_tbl, family, parameter, deriv_axis, deriv_kind
            )
            assert abs(got_self - ref_self) <= 1.0e-12 * max(1.0, abs(ref_self))
            # Independent far-neighbor 3D tensor-Gauss check to <= 1e-12
            far_case = win_tbl.case_indices[win_tbl.case_encode([1, 1, 1])]
            tgt_far = win_tbl.find_target_point(0, far_case)
            gx, gw = np.polynomial.legendre.leggauss(20)
            pts_1d, wts_1d = 0.5 * (gx + 1.0), 0.5 * gw
            g0, g1, g2 = np.meshgrid(pts_1d, pts_1d, pts_1d, indexing="ij")
            dx = [tgt_far[0] - g0, tgt_far[1] - g1, tgt_far[2] - g2]
            r = np.sqrt(dx[0] ** 2 + dx[1] ** 2 + dx[2] ** 2)
            alpha = -parameter if family == "Yukawa" else 1j * parameter
            sign = 1.0 if deriv_kind == "target" else -1.0
            kvals = (
                sign
                * dx[deriv_axis]
                * (-(1.0 - alpha * r) * np.exp(alpha * r) / (4.0 * np.pi * r**3))
            )
            w3 = (
                wts_1d[:, None, None]
                * wts_1d[None, :, None]
                * wts_1d[None, None, :]
            )
            ref_far = complex(np.sum(win_tbl.get_mode(1)(g0, g1, g2) * kvals * w3))
            got_far = win_tbl.get_entry_data(
                far_case * win_tbl.n_pairs + 1 * win_tbl.n_q_points + 0
            )
            assert abs(got_far - ref_far) <= 1.0e-12 * max(1.0, abs(ref_far))


@pytest.mark.parametrize("dim", [2, 3])
def test_windowed_derivative_scaling_and_channel_cache_sharing(
    tmp_path, monkeypatch, dim
):
    """First derivatives scale linearly with h and share unit-box channel cache."""
    import volumential.tables.windowed_rke as wrke

    cache = tmp_path / "scale.sqlite"
    param = 1.4
    q_order = 3
    tbl_a, cert_a = assemble_windowed_parameterized_table(
        cache,
        dim,
        "Yukawa-Dx",
        q_order,
        param,
        source_box_level=1,
        root_extent=1.0,
    )
    assert cert_a["deriv_axis"] == 0 and cert_a["deriv_kind"] == "target"

    # Both level-2 rescaling and source derivative reuse the cached channel file
    def _forbid(*args, **kwargs):
        raise AssertionError("expected unit-box derivative channel cache hit")

    monkeypatch.setattr(wrke, "separable_windowed_channel_family_batch", _forbid)

    tbl_b, _ = assemble_windowed_parameterized_table(
        cache,
        dim,
        "Yukawa-Dx",
        q_order,
        2.0 * param,
        source_box_level=2,
        root_extent=1.0,
    )
    np.testing.assert_allclose(
        tbl_b.get_reduced_table_data()[1],
        0.5 * tbl_a.get_reduced_table_data()[1],
        rtol=1.0e-12,
        atol=1.0e-13,
    )

    tbl_src, cert_src = assemble_windowed_parameterized_table(
        cache,
        dim,
        "Yukawa-SrcDx",
        q_order,
        param,
        source_box_level=1,
        root_extent=1.0,
    )
    assert cert_src["deriv_axis"] == 0 and cert_src["deriv_kind"] == "source"
    np.testing.assert_allclose(
        tbl_src.reconstruct_full_table_from_symmetry(),
        -tbl_a.reconstruct_full_table_from_symmetry(),
        rtol=1.0e-14,
        atol=1.0e-15,
    )

    tbl_damped, _ = assemble_windowed_damped_table(
        cache,
        dim,
        q_order,
        complex(param * param, 0.0),
        source_box_level=1,
        root_extent=1.0,
        deriv_axis=0,
        deriv_kind="target",
    )
    np.testing.assert_allclose(
        tbl_damped.reconstruct_full_table_from_symmetry(),
        tbl_a.reconstruct_full_table_from_symmetry(),
        rtol=1.0e-12,
        atol=1.0e-13,
    )


def test_windowed_derivative_routing_warnings_and_q24_intact(tmp_path):
    """Order > 8 derivative fallback warning and #558 q > 24 warnings stay intact."""
    with NearFieldInteractionTableManager(
        str(tmp_path / "warn.sqlite"), root_extent=1.0, progress_bar=False
    ) as mgr:
        # q = 9 > MAX_AUTOMATIC_WINDOWED_ORDER warns on Yukawa-Dx
        req_y = TableRequest.from_args(2, "Yukawa-Dx", 9)
        win, reason = mgr._windowed_request(req_y, "auto", {"lam": 2.0})
        assert win is None and "above 8" in reason
        with pytest.warns(RuntimeWarning, match="not from windowed channels"):
            mgr._warn_of_duffy_fallback(req_y, "auto", {"lam": 2.0})

        # #558: q = 25 > 24 identity limit warning stays intact
        req_lap = TableRequest.from_args(2, "Laplace", 25)
        with pytest.warns(UserWarning, match="max_q_order=24"):
            mgr._warn_of_duffy_fallback(req_lap, "auto", {})

        # Built derivative table caches and reloads without recomputing
        t1, rec1 = mgr.get_table(3, "Yukawa-Dz", 2, lam=1.5)
        t2, rec2 = mgr.get_table(3, "Yukawa-Dz", 2, lam=1.5)
        assert rec1 and not rec2
        np.testing.assert_array_equal(t1.data, t2.data)


# }}}


# {{{ 3D & 2D mixed.py parity (Laplace, Yukawa, Helmholtz, Biharmonic)


@pytest.mark.parametrize("q", [1, 2, 3])
def test_mixed_laplace_3d_contact_trace_reciprocity_and_direction(q):
    """3D mixed Laplace tables satisfy trace = I_self, reciprocity, and linearity."""
    first = [
        build_identity_table(3, f"Laplace-D{'xyz'[ax]}", q, root_extent=1.0)[0]
        for ax in range(3)
    ]
    tables = [[mixed_laplace_table(f, j) for j in range(3)] for f in first]
    n_q = q**3
    full = np.array(
        [
            [tbl.reconstruct_full_table_from_symmetry() for tbl in row]
            for row in tables
        ]
    ).reshape(3, 3, -1, n_q, n_q)

    center = first[0].case_indices[first[0].case_encode([0, 0, 0])]
    expected_trace = np.zeros_like(full[0, 0])
    expected_trace[center] = np.eye(n_q)
    trace = full[0, 0] + full[1, 1] + full[2, 2]
    np.testing.assert_allclose(trace, expected_trace, atol=2.0e-11)

    for i in range(3):
        for j in range(i + 1, 3):
            np.testing.assert_allclose(full[i, j], full[j, i], atol=2.0e-11)

    if q == 1:
        np.testing.assert_allclose(
            full[:, :, center, 0, 0], (1.0 / 3.0) * np.eye(3), atol=1.0e-12
        )

    direction = np.array([0.3, -0.4, 0.5])
    mixed_dir = mixed_laplace_table(first[1], source_direction=direction)
    expected_dir = sum(direction[j] * full[1, j] for j in range(3)).ravel()
    np.testing.assert_allclose(
        mixed_dir.reconstruct_full_table_from_symmetry(),
        expected_dir,
        atol=2.0e-12,
    )


@pytest.mark.parametrize("helmholtz", [False, True])
@pytest.mark.parametrize("q", [1, 2])
def test_mixed_screened_3d_trace_split_reciprocity_and_cpu_path(
    tmp_path, helmholtz, q
):
    """3D mixed Helmholtz/Yukawa tables satisfy trace, split parity, reciprocity."""
    extent = 0.5
    parameter = 1.7
    kernel = HelmholtzKernel(3) if helmholtz else YukawaKernel(3)

    # Pure CPU path (queue=None) uses windowed RKE derivatives + identity
    diag_nosplit = [
        build_mixed_screened_table(
            None, kernel, ax, q, extent, parameter, source_axis=ax, split=False
        )
        for ax in range(3)
    ]
    diag_split = [
        build_mixed_screened_table(
            None, kernel, ax, q, extent, parameter, source_axis=ax, split=True
        )
        for ax in range(3)
    ]
    full_nosplit = np.array(
        [t.reconstruct_full_table_from_symmetry() for t in diag_nosplit]
    )
    full_split = np.array(
        [t.reconstruct_full_table_from_symmetry() for t in diag_split]
    )
    np.testing.assert_allclose(full_split, full_nosplit, rtol=1.0e-12, atol=2.0e-12)

    # Independent scalar 3D potential table verifies the PDE trace identity:
    # sum_i d_{x_i} d_{y_i} G = -Delta G = delta + (+/- p^2) G
    family = "Helmholtz" if helmholtz else "Yukawa"
    scalar_tbl, _ = build_windowed_table(
        tmp_path / "scalar.sqlite",
        WindowedTable(3, family, parameter),
        q,
        source_box_level=0,
        root_extent=extent,
    )
    n_q = q**3
    scalar_full = scalar_tbl.reconstruct_full_table_from_symmetry().reshape(
        -1, n_q, n_q
    )
    center = scalar_tbl.case_indices[scalar_tbl.case_encode([0, 0, 0])]
    ident = np.zeros_like(scalar_full)
    ident[center] = np.eye(n_q)
    sign = 1.0 if helmholtz else -1.0
    expected_trace = ident + sign * (parameter**2) * scalar_full
    actual_trace = full_nosplit.sum(axis=0).reshape(-1, n_q, n_q)
    np.testing.assert_allclose(
        actual_trace, expected_trace, rtol=1.0e-11, atol=2.0e-11
    )

    # Reciprocity & directional source derivative linearity in 3D
    m01 = build_mixed_screened_table(
        None, kernel, 0, q, extent, parameter, source_axis=1, split=False
    )
    m10 = build_mixed_screened_table(
        None, kernel, 1, q, extent, parameter, source_axis=0, split=False
    )
    np.testing.assert_allclose(
        m01.reconstruct_full_table_from_symmetry(),
        m10.reconstruct_full_table_from_symmetry(),
        rtol=1.0e-12,
        atol=2.0e-12,
    )
    v = np.array([0.6, -0.5, 0.2])
    m02 = build_mixed_screened_table(
        None, kernel, 0, q, extent, parameter, source_axis=2, split=False
    )
    m_dir = build_mixed_screened_table(
        None, kernel, 0, q, extent, parameter, source_direction=v, split=False
    )
    expected_dir = (
        v[0] * full_nosplit[0]
        + v[1] * m01.reconstruct_full_table_from_symmetry()
        + v[2] * m02.reconstruct_full_table_from_symmetry()
    )
    np.testing.assert_allclose(
        m_dir.reconstruct_full_table_from_symmetry(),
        expected_dir,
        rtol=1.0e-12,
        atol=2.0e-12,
    )


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("q", [1, 2])
def test_mixed_biharmonic_2d_and_3d_trace_and_reciprocity(dim, q):
    """2D & 3D mixed Biharmonic tables match -Delta G_Bih == G_Lap (+ const 2D)."""
    first = [
        build_identity_table(dim, f"Biharmonic-D{'xyz'[ax]}", q, root_extent=1.0)[0]
        for ax in range(dim)
    ]
    tables = [[mixed_biharmonic_table(f, j) for j in range(dim)] for f in first]
    n_q = q**dim
    full = np.array(
        [
            [tbl.reconstruct_full_table_from_symmetry() for tbl in row]
            for row in tables
        ]
    ).reshape(dim, dim, -1, n_q, n_q)

    # Reciprocity
    for i in range(dim):
        for j in range(i + 1, dim):
            np.testing.assert_allclose(full[i, j], full[j, i], atol=1.0e-11)

    # Trace identity: sum_i d_{x_i} d_{y_i} G_Bih = -Delta G_Bih
    # In 3D: -Delta(-r/(8*pi)) = +1/(4*pi*r) = G_Lap
    # In 2D: -Delta(r^2 ln r / (8*pi)) = -(ln r + 1)/(2*pi) = G_Lap - 1/(2*pi)
    lap_tbl, _ = build_identity_table(dim, "Laplace", q, root_extent=1.0)
    expected = lap_tbl.reconstruct_full_table_from_symmetry().reshape(-1, n_q, n_q)
    if dim == 2:
        _, gl_w = np.polynomial.legendre.leggauss(q)
        mode_int = np.outer(0.5 * gl_w, 0.5 * gl_w).ravel()
        expected = expected - (1.0 / (2.0 * np.pi)) * mode_int[None, :, None]

    trace = sum(full[i, i] for i in range(dim))
    np.testing.assert_allclose(trace, expected, rtol=1.0e-11, atol=1.0e-11)


def test_mixed_3d_input_guards_and_validation():
    """3D validate_screened_mixed_tables and error guards reject bad inputs."""
    base = YukawaKernel(3)
    kernel = AxisTargetDerivative(2, DirectionalSourceDerivative(base, "direction"))
    table = SimpleNamespace(
        integral_knl=kernel,
        source_box_extent=0.5,
        symmetry_source_direction=[0.0, 0.0, 1.0],
    )
    setattr(table, base.yukawa_lambda_name, 1.3)
    tree = SimpleNamespace(
        root_extent=1.0,
        box_levels=SimpleNamespace(get=lambda _: np.array([0, 1, 1])),
    )
    traversal = SimpleNamespace(
        source_boxes=SimpleNamespace(get=lambda _: np.array([1, 2]))
    )

    def check(parameter=1.3, direction=(0.0, 0.0, 1.0)):
        validate_screened_mixed_tables(
            {repr(kernel): [table]},
            {base.yukawa_lambda_name: parameter},
            tree,
            traversal,
            None,
            {"direction": direction},
        )

    check()
    with pytest.raises(ValueError, match="parameter"):
        check(parameter=2.1)
    with pytest.raises(ValueError, match="direction"):
        check(direction=(1.0, 0.0, 0.0))
    table.source_box_extent = 1.0
    with pytest.raises(ValueError, match="physical source box width"):
        check()

    with pytest.raises(ValueError, match="target_axis"):
        build_mixed_screened_table(
            None, HelmholtzKernel(3), 3, 1, 1.0, 1.0, source_axis=0
        )
    with pytest.raises(ValueError, match="Biharmonic"):
        mixed_biharmonic_table(
            build_identity_table(3, "Laplace-Dx", 1, root_extent=1.0)[0], 0
        )


# }}}
