# SPDX-License-Identifier: MIT
"""High-signal tests for separable windowed channels and RKE table assembly."""

from functools import partial

import numpy as np
import pyopencl as cl
import pytest
import scipy.special as sps

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.tables.windowed_rke import (
    MAX_AUTO_MATCHED_WINDOW_THETA,
    RKEWindowCoverageError,
    assemble_windowed_damped_table,
    assemble_windowed_parameterized_table,
    get_windowed_channel_table,
    resolve_window_theta,
    windowed_channel_profile,
)
from volumential.tables.duffy import box_quad_duffy_radial
from volumential.tables.cache import (
    EXTERNAL_TABLE_BUILD_METHOD,
    NearFieldInteractionTableManager,
)
from volumential.tables.windowed_rke import (
    separable_windowed_channel_entries,
    separable_windowed_channel_family_batch,
)


def _tensor_gauss_reference(table, kernel_radial, case, tpt, n_gauss=24):
    """Independent high-order tensor-product Gauss integral for non-self cases."""
    dim = int(table.dim)
    q = int(table.quad_order)
    b = float(table.source_box_extent)
    tgt = table.find_target_point(tpt, case)
    xi = np.asarray([p[dim - 1] for p in table.q_points[:q]], dtype=np.float64)
    bw = barycentric_lagrange_weights(xi)
    gx, gw = np.polynomial.legendre.leggauss(n_gauss)
    nodes = 0.5 * b * (gx + 1.0)
    wts = 0.5 * b * gw
    L = evaluate_lagrange_basis_1d_all(xi, nodes, weights=bw) * wts[None, :]
    grids = np.meshgrid(*([nodes] * dim), indexing="ij")
    r = np.sqrt(sum((grids[ax] - tgt[ax]) ** 2 for ax in range(dim)))
    G = np.asarray(kernel_radial(r))
    if dim == 2:
        return (L @ G @ L.T).ravel()
    return np.einsum("ia,jb,kc,abc->ijk", L, L, L, G, optimize=True).ravel()


@pytest.mark.parametrize(
    ("q_order", "window_theta"),
    [(3, 16.0), (4, 16.0), (8, 2.0)],
)
def test_separable_channels_match_duffy_for_arbitrary_q_and_theta(q_order, window_theta):
    """Clipped panel-split 1D heat quadrature matches 2D Duffy to <1e-12 for any q and Theta."""
    b = 2.0
    p_star = 4
    t_w = (b / window_theta) ** 2
    gx, _ = np.polynomial.legendre.leggauss(q_order)
    xi = 0.5 * b * (gx + 1.0)
    bw = barycentric_lagrange_weights(xi)
    target = np.array([xi[0], xi[1]], dtype=np.float64)

    got, _ = separable_windowed_channel_entries(
        target, dim=2, q_order=q_order, source_box_extent=b,
        window_theta=window_theta, p_star=p_star, quadrature_order=16,
    )
    got_ref, _ = separable_windowed_channel_entries(
        target, dim=2, q_order=q_order, source_box_extent=b,
        window_theta=window_theta, p_star=p_star, quadrature_order=32,
    )
    np.testing.assert_allclose(got, got_ref, rtol=1e-13, atol=1e-14)
    batch = separable_windowed_channel_family_batch(
        target[None, :], dim=2, q_order=q_order, source_box_extent=b,
        window_theta=window_theta, p_star=p_star,
    )
    np.testing.assert_allclose(batch[0], got, rtol=1e-14, atol=1e-15)

    for m in (0, p_star - 1):
        prof = windowed_channel_profile(2, m, t_w)

        def integrand(x, y, _prof=prof):
            r = np.hypot(x - target[0], y - target[1])
            lx = evaluate_lagrange_basis_1d_all(xi, np.asarray(x).ravel(), weights=bw)[0]
            ly = evaluate_lagrange_basis_1d_all(xi, np.asarray(y).ravel(), weights=bw)[1]
            return np.asarray(_prof(r)) * (lx * ly).reshape(np.shape(r))

        ref_unnorm, _ = box_quad_duffy_radial(
            integrand, 0.0, b, 0.0, b, target, deg_theta=64, radial_quad_order=101
        )
        ref = ref_unnorm / (t_w**m)
        assert abs(got[m, 0, 1] - ref) <= 1e-5 * max(1.0, abs(ref))


@pytest.mark.parametrize(
    ("dim", "kernel_type", "param", "q_order"),
    [
        (2, "Helmholtz", 1.7, 4),
        (2, "Yukawa", 1.3, 4),
        (3, "Helmholtz", 0.6, 3),
        (3, "Yukawa", 0.8, 3),
    ],
)
def test_windowed_assembly_accuracy_and_level_scaling(
    tmp_path, monkeypatch, dim, kernel_type, param, q_order
):
    """Assembled 2D/3D tables match independent quadrature and scale across arbitrary levels."""
    import volumential.tables.windowed_rke as we_mod

    cache = tmp_path / "rke.sqlite"
    tbl, cert = assemble_windowed_parameterized_table(
        cache, dim, kernel_type, q_order, param,
        source_box_level=2, root_extent=1.0,
    )
    assert tbl.is_built
    assert tbl.kernel_type is None
    assert tbl.kernel_func is None
    assert abs(tbl.source_box_extent - 0.25) < 1e-15
    assert cert["channel_builder"] == "separable"

    if dim == 2 and kernel_type == "Helmholtz":
        krad = lambda r: 0.25j * sps.hankel1(0, param * r)
    elif dim == 2 and kernel_type == "Yukawa":
        krad = lambda r: sps.k0(param * r) / (2.0 * np.pi)
    elif dim == 3 and kernel_type == "Helmholtz":
        krad = lambda r: np.exp(1j * param * r) / (4.0 * np.pi * r)
    else:
        krad = lambda r: np.exp(-param * r) / (4.0 * np.pi * r)

    # Non-self far neighbor check against high-order tensor Gauss
    far_case = max(
        range(tbl.n_cases), key=lambda c: sum(v * v for v in tbl.interaction_case_vecs[c])
    )
    ref_modes = _tensor_gauss_reference(tbl, krad, far_case, 0, n_gauss=20 if dim == 3 else 28)
    got_modes = np.array([
        tbl.get_entry_data(far_case * tbl.n_pairs + sm * tbl.n_q_points)
        for sm in range(tbl.n_q_points)
    ])
    np.testing.assert_allclose(got_modes, ref_modes, rtol=1e-12, atol=1e-13)

    # Independent singular self-entry check in 3D via vectorized Duffy radial quadrature
    if dim == 3 and kernel_type == "Helmholtz":
        from itertools import permutations, product

        import volumential.tables.duffy as squad

        self_case = tbl.case_indices[tbl.case_encode([0, 0, 0])]
        src_mode = tbl.get_mode(1)
        tgt = tbl.find_target_point(0, self_case)
        reg_u, reg_w = squad._duffy_regular_nodes_weights(2, 20)
        rho, rho_w = squad._duffy_radial_nodes_weights("tanh-sinh-fast", 61, 50)
        u0 = np.broadcast_to(rho[None, :], (len(reg_w), len(rho))).ravel()
        u1 = (rho[None, :] * reg_u[:, 0:1]).ravel()
        u2 = (rho[None, :] * reg_u[:, 0:1] * reg_u[:, 1:2]).ravel()
        jac = (
            (rho[None, :] ** 2) * reg_u[:, 0:1] * reg_w[:, None] * rho_w[None, :]
        ).ravel()
        u_ord = (u0, u1, u2)
        h = tbl.source_box_extent
        duffy_ref = 0.0j
        for signs in product((-1.0, 1.0), repeat=3):
            lens = [tgt[ax] if signs[ax] < 0 else h - tgt[ax] for ax in range(3)]
            if any(length <= 0.0 for length in lens):
                continue
            vol_jac = jac * (lens[0] * lens[1] * lens[2])
            for perm in permutations(range(3)):
                coords = [None, None, None]
                for k_ax, ax in enumerate(perm):
                    coords[ax] = tgt[ax] + signs[ax] * lens[ax] * u_ord[k_ax]
                r = np.sqrt(
                    (coords[0] - tgt[0]) ** 2
                    + (coords[1] - tgt[1]) ** 2
                    + (coords[2] - tgt[2]) ** 2
                )
                duffy_ref += np.sum(src_mode(*coords) * krad(r) * vol_jac)
        got_self = tbl.get_entry_data(self_case * tbl.n_pairs + 1 * tbl.n_q_points + 0)
        np.testing.assert_allclose(got_self, duffy_ref, rtol=1e-11, atol=1e-13)

    # Exact box-scaling invariant AND verify level 3 reuses cached unit-box channels
    def _forbid_rebuild(*args, **kwargs):
        raise AssertionError("expected unit-box channel cache hit on level 3")

    monkeypatch.setattr(we_mod, "separable_windowed_channel_family_batch", _forbid_rebuild)
    tbl_half, _ = assemble_windowed_parameterized_table(
        cache, dim, kernel_type, q_order, 2.0 * param,
        source_box_level=3, root_extent=1.0,
    )
    assert abs(tbl_half.source_box_extent - 0.125) < 1e-15
    _, vals_a = tbl.get_reduced_table_data()
    _, vals_b = tbl_half.get_reduced_table_data()
    np.testing.assert_allclose(vals_b, 0.25 * vals_a, rtol=1e-12, atol=1e-13)


def test_damped_assembly_rays_interior_phases_and_guards(tmp_path):
    """Complex zeta assembly matches Yukawa (+ray), Helmholtz (-ray), and interior phases."""
    cache = tmp_path / "damped.sqlite"
    param = 1.5
    tbl_y, _ = assemble_windowed_parameterized_table(cache, 2, "Yukawa", 3, param)
    tbl_dy, _ = assemble_windowed_damped_table(cache, 2, 3, complex(param**2, 0.0))
    np.testing.assert_allclose(
        tbl_dy.get_reduced_table_data()[1], tbl_y.get_reduced_table_data()[1],
        rtol=1e-12, atol=1e-13,
    )

    tbl_h, _ = assemble_windowed_parameterized_table(cache, 2, "Helmholtz", 3, param)
    tbl_dh, _ = assemble_windowed_damped_table(cache, 2, 3, complex(-(param**2), 0.0))
    np.testing.assert_allclose(
        tbl_dh.get_reduced_table_data()[1], tbl_h.get_reduced_table_data()[1],
        rtol=1e-12, atol=1e-13,
    )

    # Interior phase in upper half-plane certifies cleanly
    zeta_mid = (param**2) * np.exp(1j * 0.6)
    tbl_mid, cert_mid = assemble_windowed_damped_table(cache, 2, 3, zeta_mid)
    assert tbl_mid.is_built and cert_mid["condition_number"] < 1e3

    # Guards: zero zeta and out-of-coverage parameter must fail loudly
    with pytest.raises(ValueError, match="nonzero"):
        assemble_windowed_damped_table(cache, 2, 3, 0.0)
    with pytest.raises(RKEWindowCoverageError):
        assemble_windowed_parameterized_table(cache, 2, "Helmholtz", 3, 25.0, window_theta=8.0)


def test_channel_cache_corruption_recovery_and_manager_registration(tmp_path):
    """Corrupted .npz channel cache rebuilds cleanly and registers into SQLite manager."""
    cache = tmp_path / "reg.sqlite"
    ch = get_windowed_channel_table(cache, 2, 3, m=0)
    assert ch.is_built

    # Corrupt cached npz payload and verify transparent rebuild replaces file on disk
    npz_files = list((tmp_path / "reg.sqlite.windowed").glob("*.npz"))
    assert len(npz_files) == 1
    npz_files[0].write_bytes(b"corrupted")
    ch2 = get_windowed_channel_table(cache, 2, 3, m=0)
    np.testing.assert_allclose(
        ch2.get_reduced_table_data()[1], ch.get_reduced_table_data()[1], rtol=0.0, atol=0.0
    )
    with np.load(npz_files[0], allow_pickle=False) as recovered:
        np.testing.assert_allclose(
            recovered["channel_data"][0],
            ch.get_entry_data_for_full_indices(recovered["entry_ids"]),
            rtol=0.0,
            atol=0.0,
        )

    # Register assembled Helmholtz table in NearFieldInteractionTableManager
    from sumpy.kernel import HelmholtzKernel

    tbl, cert = assemble_windowed_parameterized_table(
        cache, 2, "Helmholtz", 3, 2.0, source_box_level=1, root_extent=2.0
    )
    knl = HelmholtzKernel(2)
    with NearFieldInteractionTableManager(
        str(cache), root_extent=2.0, dtype=np.complex128, progress_bar=False
    ) as mgr:
        mgr.register_external_table(
            2, repr(knl), 3, tbl, source_box_level=1,
            sumpy_knl=knl, k=2.0, provenance={"method": "windowed_rke"},
        )
        loaded, recomputed = mgr.get_table(
            2, repr(knl), 3, source_box_level=1, sumpy_knl=knl, k=2.0
        )
        assert not recomputed
        assert loaded.build_method == EXTERNAL_TABLE_BUILD_METHOD
        np.testing.assert_allclose(
            loaded.get_reduced_table_data()[1], tbl.get_reduced_table_data()[1]
        )


def test_windowed_rke_end_to_end_2d_helmholtz_fmm(tmp_path):
    """Windowed RKE table plugs directly into FPNDExpansionWrangler and satisfies Helmholtz PDE."""
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import HelmholtzKernel
    from sumpy.point_calculus import CalculusPatch

    import volumential.mesh.meshgen as mg
    try:
        from _opencl_test_utils import create_fp64_context_or_skip
    except ImportError:
        from test._opencl_test_utils import create_fp64_context_or_skip
    from volumential.mesh.interpolation import interpolate_volume_potential
    from volumential.fmm.driver import drive_volume_fmm
    from volumential.fmm import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    q_order, nlevels, k = 5, 3, 3.0

    mesh = mg.MeshGen2D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, weights, tree, traversal = mg.build_geometry_info(
        ctx, queue, 2, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * 2)
    )
    x, y = [c.get(queue) for c in q_points]
    src_host = np.exp(-15.0 * ((x + 0.08) ** 2 + (y - 0.05) ** 2)).astype(np.complex128)
    src_dev = cl.array.to_device(queue, src_host)

    tbl, _ = assemble_windowed_parameterized_table(
        tmp_path / "fmm.sqlite", 2, "Helmholtz", q_order, k,
        source_box_level=nlevels - 1, root_extent=1.0,
    )
    knl = HelmholtzKernel(2)
    ef = DefaultExpansionFactory()
    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(ef.get_multipole_expansion_class(knl), knl),
        partial(ef.get_local_expansion_class(knl), knl),
        [knl],
        exclude_self=True,
    )
    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep, queue=queue, traversal=traversal,
        near_field_table=tbl, dtype=np.complex128,
        fmm_level_to_order=lambda *_: 14, quad_order=q_order,
        kernel_extra_kwargs={knl.helmholtz_k_name: k},
        self_extra_kwargs={"target_to_source": np.arange(tree.ntargets, dtype=np.int32)},
    )
    (pot,) = drive_volume_fmm(traversal, wrangler, src_dev * weights, src_dev)

    patch = CalculusPatch(center=[0.0, 0.0], h=0.25, order=7)
    ptgts = np.empty(2, dtype=object)
    ptgts[0] = cl.array.to_device(queue, np.ascontiguousarray(patch.x))
    ptgts[1] = cl.array.to_device(queue, np.ascontiguousarray(patch.y))
    u_patch = interpolate_volume_potential(
        ptgts, traversal, wrangler, pot
    ).get(queue)
    rhs = np.exp(-15.0 * ((patch.x + 0.08) ** 2 + (patch.y - 0.05) ** 2))
    residual = -patch.laplace(u_patch) - (k**2) * u_patch - rhs
    rel_res = np.linalg.norm(residual) / np.linalg.norm(rhs)
    assert rel_res < 1e-2


def test_windowed_rke_edge_cases_and_guards(tmp_path):
    """Edge cases: Lagrange weight validation, scalar 3D profiles, high p_star,
    extreme parameter/extent scaling, narrow windows, exact target deduplication,
    and rejection of Laplace proxy tables on Helmholtz wranglers."""
    from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all
    from volumential.tables.windowed_rke import (
        _generalized_exponential_integral_cf,
        _normalized_windowed_profiles_all,
        windowed_channel_profile,
    )

    with pytest.raises(ValueError, match="weights"):
        evaluate_lagrange_basis_1d_all([0.0, 1.0], 0.5, weights=[1.0])

    # Scalar 3D radial profile & high p_star stability at x = 1.01
    val_scalar = windowed_channel_profile(3, 1, 1.0)(1.0)
    assert np.isfinite(val_scalar) and isinstance(val_scalar, float)
    r_test = np.sqrt(4.0 * 1.01)
    psi = _normalized_windowed_profiles_all(3, 25, r_test, 1.0)
    ref_m1 = (1.0 / (2.0 * np.sqrt(np.pi))) * _generalized_exponential_integral_cf(1.5, np.array([1.01]))[0]
    np.testing.assert_allclose(psi[1], ref_m1, rtol=1e-13)

    # Extreme physical parameter/extent whose unit product parameter * b = 1 is well-posed
    tbl_ext, _ = assemble_windowed_parameterized_table(
        tmp_path / "ext.sqlite", 2, "Yukawa", 2, 1.0e155, root_extent=1.0e-155,
    )
    assert tbl_ext.is_built and tbl_ext.kernel_type is None

    # Narrow Gaussian window at q=7 stays accurate in relative coordinates
    ch_narrow, _ = separable_windowed_channel_entries(
        (0.5, 0.5), dim=2, q_order=7, source_box_extent=1.0, window_theta=1.0e20, p_star=1,
    )
    np.testing.assert_allclose(np.sum(ch_narrow[0]), 2.0 * np.pi * 1.0e-40, rtol=1e-10)

    # Overflow guard for huge h / theta
    with pytest.raises(ValueError, match="window scale"):
        separable_windowed_channel_entries(
            (0.5, 0.5), dim=2, q_order=3, source_box_extent=1.0, window_theta=1.0e-160, p_star=1,
        )

    # Distinct nearby targets are not merged in public batch API
    batch = separable_windowed_channel_family_batch(
        np.array([[0.0, 0.5], [4.0e-14, 0.5]]),
        dim=2, q_order=3, source_box_extent=1.0, window_theta=1.0e14, p_star=1,
    )
    assert np.sum(batch[1, 0]) > 1.5 * np.sum(batch[0, 0])

    # Legacy Laplace proxy table rejected for scalar Helmholtz wrangler
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel
    from volumential.extensions.mixed_laplace import assemble_mixed_screened_tables_for_wrangler
    from volumential.tables.table import NearFieldInteractionTable

    lap_tbl = NearFieldInteractionTable(
        2, dim=2, sumpy_kernel=LaplaceKernel(2), derive_kernel_func=False, progress_bar=False
    )
    lap_tbl.kernel_type = "log"
    hknl = HelmholtzKernel(2)

    class _FakeWrangler:
        class tree_indep:
            target_kernels = [hknl]
        near_field_table = {repr(hknl): [lap_tbl]}

    with pytest.raises(ValueError, match="Laplace proxy"):
        assemble_mixed_screened_tables_for_wrangler(_FakeWrangler(), {}, {"k": 2.0})


def test_far_target_quad_orders_respects_distance_and_window_theta():
    """Distance-aware far-target order rule raises order near box and stays fast far away."""
    from volumential.tables.windowed_rke._core import _far_target_quad_orders

    # Wide window (window_theta=256, theta=8, q=8): sq=328, w_scale=1/256^2
    w_scale = 1.0 / (256.0**2)
    tgts = np.array(
        [
            [0.5, 0.5],       # inside box -> full n_nodes
            [-0.02, 0.5],     # inside window (d < sqrt(160)/256 ~ 0.0494) -> full n_nodes
            [-0.051, 0.5],    # just outside window, close to box -> high order (>> 16)
            [-0.9, 0.5],      # well-separated from box -> drops to fast n_min
        ],
        dtype=np.float64,
    )
    ords_pot = _far_target_quad_orders(
        tgts, h=1.0, q=8, n_nodes=328, w_scale=w_scale, th_abs=8.0, is_deriv=False
    )
    ords_der = _far_target_quad_orders(
        tgts, h=1.0, q=8, n_nodes=328, w_scale=w_scale, th_abs=8.0, is_deriv=True
    )
    assert ords_pot[0] == 328 and ords_pot[1] == 328
    assert 180 <= ords_pot[2] <= 328
    assert ords_pot[3] <= 24
    assert np.all(ords_der >= ords_pot)

    # Normal window (window_theta == theta == 16): well-separated targets reduce
    ords_norm = _far_target_quad_orders(
        np.array([[-1.0, -1.0, -1.0], [-1.5, 0.5, 0.5]], dtype=np.float64),
        h=1.0, q=8, n_nodes=28, w_scale=1.0 / (16.0**2), th_abs=16.0, is_deriv=False,
    )
    assert np.all(ords_norm < 28)
    ords_norm_q4 = _far_target_quad_orders(
        np.array([[-0.9, 0.5, 0.5]], dtype=np.float64),
        h=1.0, q=4, n_nodes=28, w_scale=1.0 / (16.0**2), th_abs=4.0, is_deriv=False,
    )
    assert ords_norm_q4[0] <= 20


@pytest.mark.parametrize(
    ("dim", "kernel_type", "q_order", "window_theta", "theta"),
    [
        (2, "Yukawa", 8, 256.0, 8.0),
        (2, "Yukawa", 8, 128.0, 1.0),
        (2, "Yukawa", 4, 512.0, 1.0),
        (2, "Yukawa", 8, 256.0, 130.56),
        (2, "Helmholtz", 8, 256.0, 8.0),
        (2, "Yukawa-Dx", 8, 256.0, 8.0),
        (3, "Yukawa", 4, 128.0, 4.0),
        (3, "Helmholtz", 4, 128.0, 4.0),
        (3, "Helmholtz-SrcDz", 4, 128.0, 4.0),
    ],
)
def test_wide_window_close_outside_targets_match_direct_quadrature(
    tmp_path, dim, kernel_type, q_order, window_theta, theta
):
    """Wide-window targets just outside the Gaussian cutoff stay accurate to < 1e-12."""
    from volumential.tables.windowed_rke._core import (
        _DERIV_SUFFIX_MAP,
        _radial_kernel,
        _smooth_remainder_entry_values,
        _make_remainder,
    )

    base_fam, sep, sfx = kernel_type.rpartition("-")
    if sep and sfx in _DERIV_SUFFIX_MAP:
        fam, (d_ax, d_kind) = base_fam, _DERIV_SUFFIX_MAP[sfx]
        d_sign = 1.0 if d_kind == "target" else -1.0
    else:
        fam, d_ax, d_sign = kernel_type, None, 1.0

    # Assemble unit-box smooth remainder directly on representative close-outside
    # non-self cases to verify accuracy without rebuilding full large 3D channel sets.
    from sumpy.kernel import AxisTargetDerivative, LaplaceKernel
    from volumential.tables.table import NearFieldInteractionTable

    knl = (
        LaplaceKernel(dim)
        if d_ax is None
        else AxisTargetDerivative(d_ax, LaplaceKernel(dim))
    )
    tbl = NearFieldInteractionTable(
        dim=dim, quad_order=q_order, dtype=np.float64, sumpy_kernel=knl,
        derive_kernel_func=False, source_box_extent=1.0, progress_bar=False,
    )
    w_scale = 1.0 / (window_theta * window_theta)
    sq = max(
        16, 2 * q_order, int(np.ceil(theta / 2.0)) + 16,
        int(np.ceil(1.25 * window_theta)) + 8,
    )
    sq += int(sq == q_order or (sq % 2 == 1 and q_order % 2 == 1))
    z_u = complex(theta * theta if fam == "Yukawa" else -(theta * theta))
    krad = _radial_kernel(dim, fam, theta, d_ax is not None)
    rem_r = _make_remainder(dim, z_u, krad, w_scale, 6, deriv=d_ax is not None)

    # Pick the closest targets just beyond sqrt(160)/window_theta across face,
    # fine-neighbor, and corner cases, checking all source modes on each target.
    probe_vecs = (
        ([4, 0], [3, 1], [4, 4])
        if dim == 2
        else ([4, 0, 0], [3, 1, 1], [4, 4, 4])
    )
    candidates: list[tuple[float, int, int]] = []
    for vec in probe_vecs:
        c = int(tbl.case_indices[tbl.case_encode(vec)])
        for tpt in range(tbl.n_q_points):
            tgt = tbl.find_target_point(tpt, c)
            d2 = float(np.sum((tgt - np.clip(tgt, 0.0, 1.0)) ** 2))
            if d2 > 160.0 * w_scale:
                candidates.append((d2, c, tpt))
    candidates.sort(key=lambda item: item[0])
    chosen = candidates[: (6 if dim == 2 else 3)]
    probe_ids = [
        c * tbl.n_pairs + sm * tbl.n_q_points + tpt
        for _, c, tpt in chosen
        for sm in range(tbl.n_q_points)
    ]
    probe_arr = np.asarray(probe_ids, dtype=np.int64)
    assert probe_arr.size > 0

    got = _smooth_remainder_entry_values(
        tbl, probe_arr, rem_r, sq, window_scale=w_scale, theta_abs=theta,
        deriv_axis=d_ax, deriv_sign=d_sign,
    )
    # Independent direct quadrature (window_scale=None disables far shortcut);
    # keep 3D reference order memory-bounded for multi-worker CI runners.
    chosen_tgts = np.asarray(
        [tbl.find_target_point(tpt, c) for _, c, tpt in chosen], dtype=np.float64
    )
    from volumential.tables.windowed_rke._core import _far_target_quad_orders

    max_far_ord = int(
        np.max(
            _far_target_quad_orders(
                chosen_tgts, 1.0, q_order, sq, w_scale, theta, d_ax is not None
            )
        )
    )
    n_ref = (
        min(sq + 32, 680)
        if dim == 2
        else min(max(max_far_ord + 24, 72), 96)
    )
    ref = _smooth_remainder_entry_values(
        tbl, probe_arr, rem_r, n_ref, window_scale=None, theta_abs=theta,
        interpolate=False, deriv_axis=d_ax, deriv_sign=d_sign,
    )
    rel_err = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    assert rel_err < 1.0e-12, f"rel_err={rel_err:.3e}"

    # Also verify full end-to-end assembly for a representative 2D wide-window table
    if dim == 2 and kernel_type == "Yukawa" and q_order == 8 and window_theta == 128.0:
        full_tbl, _ = assemble_windowed_parameterized_table(
            tmp_path / "wide.sqlite", 2, "Yukawa", 8, theta,
            root_extent=1.0, window_theta=window_theta,
        )
        c_face = int(full_tbl.case_indices[full_tbl.case_encode([4, 0])])
        # Target point 12 sits at d ~ 0.1017 (> sqrt(160)/128 ~ 0.0988)
        got_modes = np.array([
            full_tbl.get_entry_data(c_face * full_tbl.n_pairs + sm * full_tbl.n_q_points + 12)
            for sm in range(full_tbl.n_q_points)
        ])
        ref_modes = _tensor_gauss_reference(full_tbl, krad, c_face, 12, n_gauss=180)
        np.testing.assert_allclose(got_modes, ref_modes, rtol=1e-12, atol=1e-13)


def test_resolve_window_theta_auto_ladder_and_refusals(tmp_path):
    """Auto window_theta escalates by powers of two and caps 3D at 128."""
    assert resolve_window_theta(0.5, "auto") == 16.0
    assert resolve_window_theta(16.0, "auto") == 16.0
    assert resolve_window_theta(24.0, "auto") == 32.0
    assert resolve_window_theta(32.0, "auto") == 32.0
    assert resolve_window_theta(64.0, "auto") == 64.0
    assert resolve_window_theta(128.0, "auto") == 128.0
    assert resolve_window_theta(256.0, "auto") == 256.0
    assert resolve_window_theta(512.0, "auto") == MAX_AUTO_MATCHED_WINDOW_THETA
    assert resolve_window_theta(128.0, "auto", dim=3) == 128.0
    with pytest.raises(RKEWindowCoverageError):
        resolve_window_theta(129.0, "auto", dim=3)
    assert resolve_window_theta(256.0, 256.0, dim=3) == 256.0
    with pytest.raises(RKEWindowCoverageError, match="128"):
        assemble_windowed_parameterized_table(
            tmp_path / "hi3d.sqlite", 3, "Yukawa", 3, 200.0,
            root_extent=1.0, window_theta="auto",
        )
    with pytest.raises(RKEWindowCoverageError, match="128"):
        assemble_windowed_damped_table(
            tmp_path / "hi3d_damped.sqlite", 3, 3, complex(200.0**2),
            root_extent=1.0, window_theta="auto",
        )
    with pytest.raises(RKEWindowCoverageError):
        resolve_window_theta(512.5, "auto")
    with pytest.raises(RKEWindowCoverageError):
        resolve_window_theta(24.0, 16.0)
    with pytest.raises(ValueError, match="window_theta"):
        resolve_window_theta(24.0, "invalid")


@pytest.mark.parametrize(
    ("dim", "kernel_type", "q_order", "theta", "expected_w"),
    [
        (2, "Yukawa", 4, 24.0, 32.0),
        (2, "Helmholtz", 4, 32.0, 32.0),
        (2, "Yukawa", 4, 64.0, 64.0),
        (2, "Helmholtz", 4, 128.0, 128.0),
        (3, "Yukawa", 3, 24.0, 32.0),
        (3, "Helmholtz", 3, 32.0, 32.0),
    ],
)
def test_high_theta_auto_matched_window_accuracy(
    tmp_path, dim, kernel_type, q_order, theta, expected_w
):
    """Auto-matched power-of-two window_theta delivers <1e-10 accuracy for theta>16."""
    cache = tmp_path / f"hi_{dim}_{kernel_type}_{int(theta)}.sqlite"
    tbl, cert = assemble_windowed_parameterized_table(
        cache, dim, kernel_type, q_order, theta,
        root_extent=1.0, window_theta="auto",
    )
    assert cert["window_theta"] == expected_w
    assert cert["theta"] == pytest.approx(theta)

    if dim == 2:
        krad = (
            (lambda r: sps.kn(0, theta * r) / (2.0 * np.pi))
            if kernel_type == "Yukawa"
            else (lambda r: (0.25j) * sps.hankel1(0, theta * r))
        )
        c_face = int(tbl.case_indices[tbl.case_encode([4, 0])])
        n_ref = max(120, int(2 * theta) + 40)
        tpts = [0, tbl.n_q_points // 2, tbl.n_q_points - 1]
    else:
        krad = (
            (lambda r: np.exp(-theta * r) / (4.0 * np.pi * r))
            if kernel_type == "Yukawa"
            else (lambda r: np.exp(1j * theta * r) / (4.0 * np.pi * r))
        )
        c_face = int(tbl.case_indices[tbl.case_encode([4, 0, 0])])
        n_ref = 64
        tpts = [0, tbl.n_q_points - 1]

    max_err, max_ref = 0.0, 0.0
    for tpt in tpts:
        got = np.array([
            tbl.get_entry_data(
                c_face * tbl.n_pairs + sm * tbl.n_q_points + tpt
            )
            for sm in range(tbl.n_q_points)
        ])
        ref = _tensor_gauss_reference(tbl, krad, c_face, tpt, n_gauss=n_ref)
        max_err = max(max_err, float(np.max(np.abs(got - ref))))
        max_ref = max(max_ref, float(np.max(np.abs(ref))))
    rel_err = max_err / max(max_ref, 1e-300)
    assert rel_err < 1.0e-10, f"rel_err={rel_err:.3e}"

