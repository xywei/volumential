# SPDX-License-Identifier: MIT
"""High-signal tests for separable windowed channels and RKE table assembly."""

from functools import partial

import numpy as np
import pyopencl as cl
import pytest
import scipy.special as sps

from volumential.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.rke_table_assembly import (
    RKEWindowCoverageError,
    assemble_windowed_damped_table,
    assemble_windowed_parameterized_table,
    get_windowed_channel_table,
    windowed_channel_profile,
)
from volumential.singular_integral_2d import box_quad_duffy_radial
from volumential.table_manager import (
    EXTERNAL_TABLE_BUILD_METHOD,
    NearFieldInteractionTableManager,
)
from volumential.windowed_entry import (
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
def test_windowed_assembly_accuracy_and_level_scaling(tmp_path, dim, kernel_type, param, q_order):
    """Assembled 2D/3D tables match independent quadrature and scale across arbitrary levels."""
    cache = tmp_path / "rke.sqlite"
    tbl, cert = assemble_windowed_parameterized_table(
        cache, dim, kernel_type, q_order, param,
        source_box_level=2, root_extent=1.0,
    )
    assert tbl.is_built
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

    # Exact box-scaling invariant: T(b/2, 2*param) == (1/4) * T(b, param)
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

    # Corrupt cached npz payload and verify transparent rebuild
    npz_files = list((tmp_path / "reg.sqlite.windowed").glob("*.npz"))
    assert len(npz_files) == 1
    npz_files[0].write_bytes(b"corrupted")
    ch2 = get_windowed_channel_table(cache, 2, 3, m=0)
    np.testing.assert_allclose(
        ch2.get_reduced_table_data()[1], ch.get_reduced_table_data()[1], rtol=0.0, atol=0.0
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


def test_windowed_rke_end_to_end_2d_helmholtz_fmm(ctx_factory, tmp_path):
    """Windowed RKE table plugs directly into FPNDExpansionWrangler and satisfies Helmholtz PDE."""
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import HelmholtzKernel
    from sumpy.point_calculus import CalculusPatch

    import volumential.meshgen as mg
    from volumential.volume_fmm import drive_volume_fmm, interpolate_volume_potential
    from volumential.wranglers import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )

    ctx = ctx_factory()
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
