# SPDX-License-Identifier: MIT
"""Upsampled P2L for List 4 sources and B_3 precomputed geometry groups."""

from functools import partial
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array
from pytools.obj_array import new_1d as obj_array_1d

import volumential.mesh.meshgen as mg
from volumential.fmm.list4 import (
    LIST4_UPSAMPLING,
    build_list4_upsampled_sources,
    list4_upsampled_q_order,
    list4_upsampling_matrix,
    normalize_list4_upsampling,
)
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


@pytest.mark.parametrize(("q_order", "factor", "expected"), [
    (4, 1.5, 6), (3, 1.5, 5), (8, 1.5, 12), (6, 1.25, 8),
    (2, 1.5, 3), (5, 1, 5), (5, 2, 10),
])
def test_upsampled_q_order(q_order, factor, expected):
    assert list4_upsampled_q_order(q_order, factor) == expected


def test_normalize_list4_upsampling():
    for dim in (1, 2, 3):
        assert normalize_list4_upsampling(None, dim) == LIST4_UPSAMPLING
    assert normalize_list4_upsampling(1, 2) == normalize_list4_upsampling(1, 3) == 1.0
    assert normalize_list4_upsampling(np.float32(2.5), 3) == 2.5
    for bad in (True, "1.5", [1.5]):
        with pytest.raises(TypeError):
            normalize_list4_upsampling(bad, 2)
    for bad in (0.5, 0, -2, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            normalize_list4_upsampling(bad, 2)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("q_order", [1, 3, 4])
def test_matrix_without_upsampling_is_the_identity(dim, q_order):
    nodes, matrix = list4_upsampling_matrix(q_order, q_order, dim)
    assert nodes.shape == (dim, q_order**dim)
    assert np.allclose(matrix, np.eye(q_order**dim), atol=1e-13)


def _tensor_gauss(order, dim):
    x, w = np.polynomial.legendre.leggauss(order)
    return (
        np.array(list(product(x, repeat=dim))).T,
        np.prod(np.array(list(product(w, repeat=dim))), axis=1),
    )


def _interpolant(density, q_order, points):
    dim, gauss = points.shape[0], np.polynomial.legendre.leggauss(q_order)[0]
    b1 = [evaluate_lagrange_basis_1d_all(gauss, points[ax]) for ax in range(dim)]
    out = np.zeros(points.shape[1])
    for j, idx in enumerate(product(range(q_order), repeat=dim)):
        out += density[j] * np.prod([b1[ax][idx[ax]] for ax in range(dim)], axis=0)
    return out


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(("q_order", "fine_q_order"), [(2, 3), (3, 5), (4, 6)])
def test_matrix_integrates_the_interpolant(dim, q_order, fine_q_order):
    rng = np.random.default_rng(7)
    _, cw = _tensor_gauss(q_order, dim)
    density = rng.standard_normal(q_order**dim)
    strengths = density * cw
    fn, mat = list4_upsampling_matrix(q_order, fine_q_order, dim)
    assert np.allclose(fn, _tensor_gauss(fine_q_order, dim)[0], atol=1e-15)
    fstr = mat @ strengths

    coeffs = rng.standard_normal((dim, 2 * fine_q_order - q_order + 1))
    test_fn = lambda x: np.prod(  # noqa: E731
        [np.polynomial.polynomial.polyval(x[a], coeffs[a]) for a in range(dim)], 0
    )
    en, ew = _tensor_gauss(fine_q_order + q_order, dim)
    exact = np.sum(ew * _interpolant(density, q_order, en) * test_fn(en))
    assert abs(np.sum(fstr * test_fn(fn)) - exact) <= 1e-12 * max(1.0, abs(exact))
    assert abs(np.sum(fstr) - np.sum(strengths)) <= 1e-13


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    ("q_order", "fine_q_order"), [(1, 2), (2, 3), (3, 5), (4, 6), (6, 9), (8, 12)]
)
def test_upsampling_reproduces_polynomials_of_the_rule_degree(
    dim, q_order, fine_q_order
):
    rng = np.random.default_rng(q_order + 10 * dim)
    nodes, weights = _tensor_gauss(q_order, dim)
    fn, mat = list4_upsampling_matrix(q_order, fine_q_order, dim)
    _, fw = _tensor_gauss(fine_q_order, dim)

    coeffs = rng.standard_normal(q_order**dim)
    exps = list(product(range(q_order), repeat=dim))
    poly = lambda x: sum(  # noqa: E731
        c * np.prod([x[a] ** p for a, p in enumerate(pw)], 0)
        for c, pw in zip(coeffs, exps, strict=True)
    )
    exp_in = poly(fn) * fw
    assert np.max(np.abs(mat @ (poly(nodes) * weights) - exp_in)) <= 1e-13 * np.max(
        np.abs(exp_in)
    )
    exp_out = (fn[0] ** q_order) * fw
    assert np.max(
        np.abs(mat @ ((nodes[0] ** q_order) * weights) - exp_out)
    ) > 1e-6 * np.max(np.abs(exp_out))


def _two_box_layout(rng, dim, q_order, *, perturb=0.0, count=None):
    ctrs = np.zeros((dim, 3))
    ctrs[:, 1], ctrs[:, 2] = -0.25, 0.25
    ref, _ = _tensor_gauss(q_order, dim)
    srcs, starts, counts = [], [], []
    for ibox in (1, 2):
        pts = (ctrs[:, ibox, None] + 0.25 * ref)[:, rng.permutation(ref.shape[1])]
        starts.append(sum(p.shape[1] for p in srcs))
        counts.append(pts.shape[1])
        srcs.append(pts)
    sources = np.concatenate(srcs, axis=1)
    sources[0, -1] += perturb
    cnts = np.array([0, *counts], dtype=np.int32)
    if count is not None:
        cnts[2] = count
    return {
        "sources": sources, "box_centers": ctrs, "box_levels": np.array([0, 1, 1]),
        "root_extent": 1.0, "box_source_starts": np.array([0, *starts], np.int32),
        "box_source_counts_nonchild": cnts,
    }


@pytest.mark.parametrize("dim", [2, 3])
def test_upsampled_sources_follow_the_nodes_in_any_order(dim):
    rng = np.random.default_rng(3)
    q, fq = 3, 5
    layout = _two_box_layout(rng, dim, q)
    up, reason = build_list4_upsampled_sources(
        lists=np.array([2, 1, 2]), q_order=q, fine_q_order=fq, **layout
    )
    assert reason is None and up.source_boxes.tolist() == [1, 2]
    ref, weights = _tensor_gauss(q, dim)
    fref, fw = _tensor_gauss(fq, dim)
    nf = fq**dim
    for row, ibox in enumerate(up.source_boxes):
        c = layout["box_centers"][:, ibox, None]
        assert np.allclose(layout["sources"][:, up.gather[row]], c + 0.25 * ref)
        st = up.box_source_starts[ibox]
        assert up.box_source_counts_nonchild[ibox] == nf
        assert np.allclose(up.sources[:, st : st + nf], c + 0.25 * fref)
    assert up.box_source_counts_nonchild[0] == 0

    dens = 1 + layout["sources"][0] - 2 * layout["sources"][-1]
    strengths = np.empty_like(dens)
    for row in range(2):
        strengths[up.gather[row]] = dens[up.gather[row]] * weights * 0.25**dim
    fdens = 1 + up.sources[0] - 2 * up.sources[-1]
    assert np.allclose(
        up.upsample(strengths), fdens * np.tile(fw, 2) * 0.25**dim, atol=1e-14
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_shuffled_strengths_stay_on_device(dtype, monkeypatch):
    from sumpy.array_context import PyOpenCLArrayContext

    queue = cl.CommandQueue(create_fp64_context_or_skip())
    rng = np.random.default_rng(29)
    up, reason = build_list4_upsampled_sources(
        lists=np.array([2, 1, 2]), q_order=3, fine_q_order=5,
        **_two_box_layout(rng, 2, 3),
    )
    assert reason is None
    n = int(up.gather.max()) + 1
    w = rng.normal(size=n)
    if np.issubdtype(dtype, np.complexfloating):
        w = w + 1j * rng.normal(size=n)
    w = w.astype(dtype)
    vals, gather, mat = (
        cl.array.to_device(queue, a) for a in (w, up.gather, up.matrix)
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            cl.array.Array, "get", lambda *a, **k: pytest.fail("copied to host")
        )
        res = up.upsample_device(PyOpenCLArrayContext(queue), vals, gather, mat)
    assert res.dtype == np.result_type(dtype, np.float64)
    np.testing.assert_allclose(res.get(), up.upsample(w), atol=2e-13)


@pytest.mark.parametrize("dim", [2, 3])
def test_upsampled_sources_refuse_a_foreign_layout(dim):
    rng = np.random.default_rng(5)
    for kw, pat in (({"perturb": 1e-3}, "Gauss nodes"), ({"count": 3**dim - 1}, "sources where")):
        up, reason = build_list4_upsampled_sources(
            lists=np.array([1, 2]), q_order=3, fine_q_order=5,
            **_two_box_layout(rng, dim, 3, **kw),
        )
        assert up is None and pat in reason


def _split_twice_geometry(ctx, queue, dim, q_order, domain=(-0.5, 0.5)):
    lo, hi = domain
    pt = (lo + hi) / 2 + (hi - lo) * np.array([0.1, 0.07, 0.04][:dim])
    mesh = {2: mg.MeshGen2D, 3: mg.MeshGen3D}[dim](
        q_order, 4 if dim == 2 else 3, lo, hi, queue=queue
    )
    for _ in range(2):
        hs = 0.5 * mesh.get_cell_measures() ** (1 / dim)
        (ileaf,) = np.flatnonzero(
            np.all(np.abs(mesh.get_cell_centers() - pt) < hs[:, None], axis=1)
        )
        ref = np.zeros(mesh.boxtree.nboxes, dtype=bool)
        ref[mesh.boxtree.active_boxes.get()[ileaf]] = True
        mesh.boxtree.refine_and_coarsen(
            refine_flags=ref, coarsen_flags=np.zeros_like(ref)
        )
    return mg.build_geometry_info(
        ctx, queue, dim, q_order, mesh, bbox=np.array([domain] * dim)
    )


def _density(x):
    return np.cos(3 * x[0] + 1) * np.exp(x[1]) + x[-1] ** 2


def _green(dim, tgts, srcs):
    d = np.sqrt(np.sum((tgts[:, :, None] - srcs[:, None, :]) ** 2, axis=0))
    return -np.log(d) / (2 * np.pi) if dim == 2 else 1 / (4 * np.pi * d)


def _list4_reference(queue, tree, trav, *, q_order, density, weights):
    h = lambda a: a.get(queue)  # noqa: E731
    dim = tree.dimensions
    nodes = np.array([h(tree.sources[i]) for i in range(dim)])
    centers, levels, parents = (
        h(tree.box_centers), h(tree.box_levels), h(tree.box_parent_ids)
    )
    starts, counts = h(tree.box_source_starts), h(tree.box_source_counts_nonchild)
    l4s, l4l = h(trav.from_sep_bigger_starts), h(trav.from_sep_bigger_lists)
    list4 = {
        int(b): l4l[l4s[i] : l4s[i + 1]]
        for i, b in enumerate(h(trav.target_or_target_parent_boxes))
    }
    fref, fw = _tensor_gauss(3 * q_order, dim)
    gauss = np.polynomial.legendre.leggauss(q_order)[0]
    exact, point = np.zeros(nodes.shape[1]), np.zeros(nodes.shape[1])
    for leaf in np.flatnonzero(counts[: tree.nboxes]):
        tgts = slice(starts[leaf], starts[leaf] + counts[leaf])
        srcs_of, box = [], int(leaf)
        while True:
            srcs_of.extend(list4.get(box, []))
            if box == 0:
                break
            box = int(parents[box])
        for src in srcs_of:
            sn = slice(starts[src], starts[src] + counts[src])
            half = 0.5 * tree.root_extent / 2 ** levels[src]
            ref = (nodes[:, sn] - centers[:, src, None]) / half
            idx = np.zeros(ref.shape[1], np.int64)
            for ax in range(dim):
                idx = idx * q_order + np.argmin(np.abs(ref[ax][:, None] - gauss), 1)
            td = np.empty(q_order**dim)
            td[idx] = density[sn]
            fpts = centers[:, src, None] + half * fref
            fstr = half**dim * fw * _interpolant(td, q_order, fref)
            exact[tgts] += _green(dim, nodes[:, tgts], fpts) @ fstr
            point[tgts] += _green(dim, nodes[:, tgts], nodes[:, sn]) @ weights[sn]
    return exact, point


def _list4_far_field(wrangler, trav, weights):
    loc, _ = wrangler.form_locals(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes, trav.from_sep_bigger_starts,
        trav.from_sep_bigger_lists, weights,
    )
    loc, _ = wrangler.refine_locals(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes, loc,
    )
    pot, _ = wrangler.eval_locals(
        trav.level_start_target_box_nrs, trav.target_boxes, loc
    )
    return pot[0] if pot.dtype == object else pot


def _fake_table(q_order):
    return SimpleNamespace(source_box_extent=1.0, quad_order=q_order, is_built=True)


def _make_sumpy_factory(
    ctx, queue, trav, knl, q_order, fmm_order,
    *, dtype=np.float64, local_cls=None, expn_kwargs=None,
):
    from sumpy.expansion import DefaultExpansionFactory

    from volumential.fmm import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )

    ef = DefaultExpansionFactory()
    ekw = expn_kwargs or {}
    l_cls = local_cls or ef.get_local_expansion_class(knl)
    ti = FPNDTreeIndependentDataForWrangler(
        ctx, partial(ef.get_multipole_expansion_class(knl), knl, **ekw),
        partial(l_cls, knl, **ekw), [knl], exclude_self=True,
    )
    return ti, lambda **kw: FPNDExpansionWrangler(
        tree_indep=ti, queue=queue, traversal=trav,
        near_field_table=[_fake_table(q_order)], dtype=dtype,
        fmm_level_to_order=lambda k, ka, t, lev: fmm_order,
        quad_order=q_order, **kw,
    )


def _sumpy_list4_setup(ctx, dim, q_order, fmm_order, domain=(-0.5, 0.5)):
    from sumpy.kernel import LaplaceKernel

    queue = cl.CommandQueue(ctx)
    qp, qw, tree, trav = _split_twice_geometry(ctx, queue, dim, q_order, domain)
    assert len(trav.from_sep_bigger_lists) > 0
    _, make_wr = _make_sumpy_factory(
        ctx, queue, trav, LaplaceKernel(dim), q_order, fmm_order
    )
    return queue, qp, qw, tree, trav, make_wr


LIST4_CASES = [
    (2, 6, 20, {"upsampled": 1e-9, "point_sum": 1e-10}),
    (3, 3, 12, {"upsampled": 1e-5, "point_sum": 1e-6}),
]


@pytest.mark.parametrize("backend", ["sumpy", "fmmlib"])
@pytest.mark.parametrize(("dim", "q_order", "fmm_order", "bounds"), LIST4_CASES)
def test_list4_far_field_integrates_the_interpolant(
    fp64_queue, backend, dim, q_order, fmm_order, bounds
):
    ctx, queue = fp64_queue.context, fp64_queue
    if backend == "sumpy":
        queue, qp, qw, tree, trav, make_wr = _sumpy_list4_setup(
            ctx, dim, q_order, fmm_order
        )
        uw = _density(np.array([qp[i].get(queue) for i in range(dim)])) * qw.get(queue)
        w_dev = make_wr().reorder_sources(cl.array.to_device(queue, uw))
        w_host = w_dev.get(queue)
        ff = lambda wr: _list4_far_field(wr, trav, obj_array_1d([w_dev])).get(queue)  # noqa: E731
    else:
        pytest.importorskip("pyfmmlib")
        from sumpy.kernel import LaplaceKernel

        from volumential.fmm import (
            FPNDFMMLibExpansionWrangler,
            FPNDFMMLibTreeIndependentDataForWrangler,
        )

        qp, qw, tree, trav = _split_twice_geometry(ctx, queue, dim, q_order)
        ti = FPNDFMMLibTreeIndependentDataForWrangler(
            ctx, None, None, [LaplaceKernel(dim)], exclude_self=True
        )
        make_wr = lambda **kw: FPNDFMMLibExpansionWrangler(  # noqa: E731
            ti, queue, tree, [_fake_table(q_order)], np.complex128,
            lambda k, ka, t, lev: fmm_order, q_order, traversal=trav, **kw,
        )
        wr0 = make_wr()
        uw = _density(np.array([qp[i].get(queue) for i in range(dim)])) * qw.get(queue)
        w_host, sc = wr0.reorder_sources(uw), wr0.get_scale_factor()
        ff = lambda wr: np.real(sc * _list4_far_field(wr, wr.traversal, [w_host]))  # noqa: E731

    tnodes = np.array([tree.sources[i].get(queue) for i in range(dim)])
    exact, point = _list4_reference(
        queue, tree, trav, q_order=q_order, density=_density(tnodes), weights=w_host
    )
    scale = np.max(np.abs(exact))
    wr = make_wr()
    up_err = np.max(np.abs(ff(wr) - exact)) / scale
    assert up_err < bounds["upsampled"]
    assert wr.list4_upsampling == LIST4_UPSAMPLING
    assert wr.list4_upsampled_q_order == list4_upsampled_q_order(
        q_order, LIST4_UPSAMPLING
    )
    plain = ff(make_wr(list4_upsampling=1))
    assert np.max(np.abs(plain - point)) / scale < bounds["point_sum"]
    assert np.max(np.abs(plain - exact)) / scale > 30 * up_err


@pytest.mark.parametrize("order", [2, 15])
def test_geometry_maps_reuse_the_rule_with_new_strengths(
    fp64_queue, order, monkeypatch
):
    from sumpy.kernel import LaplaceKernel

    from volumential.fmm import list4

    queue, _, _, tree, trav, make_wr = _sumpy_list4_setup(
        fp64_queue.context, 3, 2, order, domain=(0.31, 3.06)
    )
    direct = make_wr(list4_upsampling=1.5, list4_precompute=False)
    cached = make_wr()
    assert cached.list4_upsampling == LIST4_UPSAMPLING and cached.list4_precompute is True

    unit_calls, orig_unit = [], list4._unit_columns
    monkeypatch.setattr(
        list4, "_unit_columns",
        lambda wr, lev, nodes, ctr, **kw: (
            unit_calls.append(nodes.shape[1]), orig_unit(wr, lev, nodes, ctr, **kw)
        )[1],
    )
    list4.clear_list4_canonical_cache()
    info0 = list4._b3_canonical_laplace3d_bank.cache_info()

    args = (
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes, trav.from_sep_bigger_starts,
        trav.from_sep_bigger_lists,
    )
    rng, prev = np.random.default_rng(387), None
    for _ in range(2):
        strength = cl.array.to_device(queue, rng.normal(size=tree.nsources))
        expected, _ = direct.form_locals(*args, obj_array_1d([strength]))
        padded = np.zeros(2 * tree.nsources)
        padded[1::2] = strength.get()
        actual, _ = cached.form_locals(
            *args, obj_array_1d([cl.array.to_device(queue, padded)[1::2]])
        )
        np.testing.assert_allclose(actual.get(), expected.get(), rtol=1e-13, atol=1e-13)
        assert prev is None or prev is cached._list4_geometry_cache
        prev = cached._list4_geometry_cache
        assert unit_calls == []

    info1 = list4._b3_canonical_laplace3d_bank.cache_info()
    assert info1.misses == info0.misses + 1
    fresh_act, _ = make_wr().form_locals(*args, obj_array_1d([strength]))
    np.testing.assert_allclose(fresh_act.get(), expected.get(), rtol=1e-13, atol=1e-13)
    info2 = list4._b3_canonical_laplace3d_bank.cache_info()
    assert info2.misses == info1.misses and info2.hits > info1.hits and unit_calls == []

    if order == 2:
        _, mk_u = _make_sumpy_factory(
            queue.context, queue, trav, LaplaceKernel(3), 2, order,
            expn_kwargs={"use_rscale": False},
        )
        exp_u, _ = mk_u(list4_upsampling=1.5, list4_precompute=False).form_locals(
            *args, obj_array_1d([strength])
        )
        got_u, _ = mk_u(list4_upsampling=1.5, list4_precompute=True).form_locals(
            *args, obj_array_1d([strength])
        )
        np.testing.assert_allclose(got_u.get(), exp_u.get(), rtol=1e-13, atol=1e-13)
        assert len(unit_calls) > 0


def test_b3_list4_full_taylor_arbitrary_offsets_and_helmholtz_auto(fp64_queue):
    """Verify full VolumeTaylor, arbitrary non-2:1 offsets, and 3D Helmholtz auto."""
    from sumpy.expansion.local import VolumeTaylorLocalExpansion
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel

    from volumential.fmm import list4

    ctx, queue, q_order, order = fp64_queue.context, fp64_queue, 3, 5
    _, _, tree, trav = _split_twice_geometry(ctx, queue, 3, q_order, domain=(-0.3, 1.1))
    args = (
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes, trav.from_sep_bigger_starts,
        trav.from_sep_bigger_lists,
    )
    rng = np.random.default_rng(77)
    strength = cl.array.to_device(queue, rng.standard_normal(tree.nsources))

    ti_full, mk_full = _make_sumpy_factory(
        ctx, queue, trav, LaplaceKernel(3), q_order, order,
        local_cls=VolumeTaylorLocalExpansion,
    )
    wr_dir, wr_b3 = mk_full(list4_upsampling=1.5, list4_precompute=False), mk_full()
    assert wr_b3.list4_precompute is True
    np.testing.assert_allclose(
        wr_b3.form_locals(*args, obj_array_1d([strength]))[0].get(),
        wr_dir.form_locals(*args, obj_array_1d([strength]))[0].get(),
        rtol=1e-13, atol=1e-13,
    )

    expn = ti_full.local_expansion(order)
    cids = tuple(tuple(int(v) for v in mi) for mi in expn.get_coefficient_identifiers())
    fq = list4_upsampled_q_order(q_order, LIST4_UPSAMPLING)
    arb_xyz = np.array([[0.375, 1.125, 1.625], [2.25, 0.125, 0.875]])
    unit_maps = list4._eval_laplace3d_unit_maps_arbitrary(arb_xyz, cids, q_order, fq, order)
    fref, dmat = list4_upsampling_matrix(q_order, fq, 3)
    raw_ref = list4._unit_columns(
        wr_dir, 0, np.tile(0.5 * fref, (1, len(arb_xyz))),
        np.repeat(arb_xyz.T, fq**3, axis=1), rscale=1.0,
    )
    np.testing.assert_allclose(
        unit_maps, list4._compose_columns(raw_ref, len(arb_xyz), fq**3, len(expn), dmat),
        rtol=1e-13, atol=1e-13,
    )

    _, mk_h = _make_sumpy_factory(
        ctx, queue, trav, HelmholtzKernel(3), q_order, 4, dtype=np.complex128
    )
    wr_ha = mk_h(kernel_extra_kwargs={"k": 1.5})
    assert wr_ha.list4_upsampling == LIST4_UPSAMPLING and wr_ha.list4_precompute is False
    wr_he = mk_h(kernel_extra_kwargs={"k": 1.5}, list4_upsampling=1.5, list4_precompute=False)
    wc = cl.array.to_device(
        queue,
        (rng.standard_normal(tree.nsources) + 1j * rng.standard_normal(tree.nsources)),
    )
    np.testing.assert_allclose(
        wr_ha.form_locals(*args, obj_array_1d([wc]))[0].get(),
        wr_he.form_locals(*args, obj_array_1d([wc]))[0].get(),
        rtol=1e-13, atol=1e-13,
    )
    with pytest.raises(ValueError, match="list4_precompute"):
        mk_h(kernel_extra_kwargs={"k": 1.5}, list4_precompute=True)
    with pytest.raises(ValueError, match="list4_precompute"):
        mk_full(list4_precompute="bogus")


def test_uniform_tree_takes_the_point_quadrature_path(fp64_queue):
    from sumpy.kernel import LaplaceKernel

    ctx, queue, dim, q_order = fp64_queue.context, fp64_queue, 2, 4
    mesh = mg.MeshGen2D(q_order, 4, -0.5, 0.5, queue=queue)
    _, _, tree, trav = mg.build_geometry_info(
        ctx, queue, dim, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * dim)
    )
    assert trav.from_sep_bigger_lists.size == 0
    _, make_wr = _make_sumpy_factory(ctx, queue, trav, LaplaceKernel(dim), q_order, 10)
    wr = make_wr()
    assert wr.list4_upsampling == LIST4_UPSAMPLING
    assert wr._get_list4_upsampled_sources(
        trav.from_sep_bigger_lists, lambda a: a.get(queue)
    ) is None
    weights = obj_array_1d([
        cl.array.to_device(queue, np.random.default_rng(13).standard_normal(tree.nsources))
    ])
    loc = lambda w: w.form_locals(  # noqa: E731
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes, trav.from_sep_bigger_starts,
        trav.from_sep_bigger_lists, weights,
    )[0].get(queue)
    assert np.array_equal(loc(wr), loc(make_wr(list4_upsampling=1)))
