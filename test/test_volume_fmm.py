# SPDX-License-Identifier: MIT
"""Tests for the volume FMM driver, guards, List 1 scaling policies, and 2D/3D accuracy."""

import gc
import logging
import sys
import time
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pyopencl.array
import pytest
from pytools.obj_array import new_1d as obj_array_1d

import volumential.mesh.meshgen as mg
from volumential.fmm import driver as volume_fmm
from volumential.mesh import interpolation as mesh_interp
from volumential.fmm.driver import ExpansionWranglerInterface

try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


logger = logging.getLogger(__name__)


# {{{ Shared lightweight test doubles & helpers


class _FakeArray:
    def __init__(self, ary):
        self._ary = np.asarray(ary)
        self.size = self._ary.size

    def with_queue(self, queue):
        return self

    def get(self, queue=None):
        return self._ary


class _StubWrangler(ExpansionWranglerInterface):
    """Minimal configurable ExpansionWranglerInterface double for driver unit tests."""

    dtype = np.float64

    def multipole_expansion_zeros(self):
        return None

    def local_expansion_zeros(self):
        return None

    def output_zeros(self):
        return np.zeros(1, dtype=self.dtype)

    def reorder_sources(self, source_array):
        return source_array

    def reorder_targets(self, target_array):
        return target_array

    def reorder_potentials(self, potentials):
        return potentials

    def form_multipoles(self, level_start_source_box_nrs, source_boxes, src_weights):
        return np.zeros(1, dtype=self.dtype), None

    def coarsen_multipoles(self, level_start_source_parent_box_nrs, source_parent_boxes, mpoles):
        return mpoles, None

    def eval_direct(self, target_boxes, neighbor_sources_starts, neighbor_sources_lists, mode_coefs):
        return np.zeros(1, dtype=self.dtype), None

    def multipole_to_local(self, *args):
        return np.zeros(1, dtype=self.dtype), None

    def eval_multipoles(self, *args):
        return np.zeros(1, dtype=self.dtype), None

    def form_locals(self, *args):
        return np.zeros(1, dtype=self.dtype), None

    def refine_locals(self, level_start, target_boxes, local_exps):
        return local_exps, None

    def eval_locals(self, level_start_target_box_nrs, target_boxes, local_exps):
        return np.zeros(1, dtype=self.dtype), None

    def finalize_potentials(self, potentials):
        return potentials


def _empty_traversal(nsources=3, ntargets=5, **tree_extra):
    empty = np.array([], dtype=np.int32)
    return SimpleNamespace(
        tree=SimpleNamespace(nsources=nsources, ntargets=ntargets, **tree_extra),
        level_start_source_box_nrs=empty,
        source_boxes=empty,
        level_start_source_parent_box_nrs=empty,
        source_parent_boxes=empty,
        target_boxes=empty,
        neighbor_source_boxes_starts=empty,
        neighbor_source_boxes_lists=empty,
    )


def _to_host(ary, queue):
    return ary.get(queue) if isinstance(ary, cl.array.Array) else np.asarray(ary)


def _make_sumpy_wrangler(
    ctx,
    queue,
    traversal,
    near_field_table,
    *,
    base_knl,
    out_knls=None,
    q_order,
    fmm_order,
    dtype=np.float64,
    exclude_self=True,
    kernel_extra_kwargs=None,
    source_extra_kwargs=None,
    list4_upsampling=None,
):
    from sumpy.expansion import DefaultExpansionFactory

    from volumential.fmm import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )

    efac = DefaultExpansionFactory()
    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(efac.get_multipole_expansion_class(base_knl), base_knl),
        partial(efac.get_local_expansion_class(base_knl), base_knl),
        list(out_knls) if out_knls is not None else [base_knl],
        exclude_self=exclude_self,
    )
    tree = traversal.tree
    self_extra = (
        {"target_to_source": np.arange(tree.ntargets, dtype=np.int32)}
        if exclude_self and getattr(tree, "sources_are_targets", False)
        else {}
    )
    return FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=traversal,
        near_field_table=near_field_table,
        dtype=dtype,
        fmm_level_to_order=lambda kernel, kernel_args, t, lev: fmm_order,
        quad_order=q_order,
        source_extra_kwargs=source_extra_kwargs or {},
        kernel_extra_kwargs=kernel_extra_kwargs or {},
        self_extra_kwargs=self_extra,
        list4_upsampling=list4_upsampling,
    )


# }}}

# {{{ Queue-free guards, helpers, and List 1 scaling policies


def test_barycentric_weights_and_interp_matrix():
    from volumential.mesh import lagrange

    nodes, weights = mesh_interp.compute_barycentric_lagrange_params(16)
    np.testing.assert_allclose(weights, lagrange.barycentric_lagrange_weights(nodes), rtol=0, atol=0)
    expected = np.zeros(16)
    expected[7] = 1.0
    np.testing.assert_array_equal(lagrange.evaluate_lagrange_basis_1d(nodes, 7, nodes, weights=weights), expected)

    src_nodes = 0.5 * (np.polynomial.legendre.leggauss(16)[0] + 1.0)
    np.testing.assert_allclose(lagrange.evaluate_lagrange_basis_1d_all(src_nodes, src_nodes).T, np.eye(16), rtol=0, atol=0)
    near_pt = np.nextafter(src_nodes[7], src_nodes[8])
    ref_row = np.array([lagrange.evaluate_lagrange_basis_1d(src_nodes, i, near_pt) for i in range(16)])
    np.testing.assert_allclose(lagrange.evaluate_lagrange_basis_1d_all(src_nodes, np.array([near_pt])).T[0], ref_row, rtol=1e-14, atol=1e-14)


def test_interpolation_target_coverage_guards(monkeypatch):
    def _fail_min(*args, **kwargs):
        raise AssertionError("cl.array.min should not be called")

    monkeypatch.setattr(cl.array, "min", _fail_min)
    mesh_interp._ensure_interpolation_target_coverage(_FakeArray([1, 2, 3]), queue=None)
    mesh_interp._ensure_interpolation_target_coverage(np.array([1, 1, 3], dtype=np.int32), queue=None)
    mesh_interp._ensure_interpolation_target_coverage(np.array([], dtype=np.int32), queue=None)

    class _EmptyNoGet:
        size = 0
        def with_queue(self, queue): return self
        def get(self, queue=None): raise AssertionError("unexpected host copy")

    mesh_interp._ensure_interpolation_target_coverage(_EmptyNoGet(), queue=None)

    with pytest.raises(ValueError, match=r"2 targets missed by interpolation lookup"):
        mesh_interp._ensure_interpolation_target_coverage(_FakeArray([1, 0, -1, 4]), queue=None)


def test_validate_table_box_particle_layout_and_cache(monkeypatch):
    import volumential.mesh.meshgen as wmod

    good_tree = SimpleNamespace(box_target_counts_nonchild=_FakeArray([16, 0, 16, 16]))
    wmod._validate_table_box_particle_layout(
        None, good_tree, np.array([0, 2], dtype=np.int32), np.array([0, 2, 3], dtype=np.int32), 16
    )
    bad_tree = SimpleNamespace(box_target_counts_nonchild=_FakeArray([16, 24, 16, 31]))
    with pytest.raises(ValueError, match="requires exactly 16 quadrature points"):
        wmod._validate_table_box_particle_layout(
            None, bad_tree, np.array([0, 1], dtype=np.int32), np.array([0, 3], dtype=np.int32), 16
        )

    calls = []
    monkeypatch.setattr(wmod, "_validate_table_box_particle_layout", lambda q, t, tb, sb, nq: calls.append(int(nq)))
    tb, sb, cache = np.array([0, 1], dtype=np.int32), np.array([1, 2], dtype=np.int32), set()
    wmod._validate_table_box_particle_layout_cached(None, object(), tb, sb, 16, cache)
    wmod._validate_table_box_particle_layout_cached(None, object(), tb, sb, 16, cache)
    wmod._validate_table_box_particle_layout_cached(None, object(), tb, sb, 25, cache)
    assert calls == [16, 25]


@pytest.mark.parametrize(
    ("raw", "expected_len", "expected_len_per"),
    [
        (np.arange(12, dtype=np.float64).reshape(3, 4), 3, 4),
        (np.arange(4, dtype=np.float64).reshape(4, 1), 1, 4),
        ([1.0, 2.0, 3.0, 4.0], 1, 4),
        (np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], dtype=object), 2, 3),
    ],
)
def test_normalize_source_fields_valid(raw, expected_len, expected_len_per):
    norm = volume_fmm._normalize_source_fields(raw, np.float64, expected_length=expected_len_per, field_name="src_weights")
    assert len(norm) == expected_len
    assert all(arr.dtype == np.float64 and len(arr) == expected_len_per for arr in norm)


def test_normalize_source_fields_rejects_point_major_and_legacy_interp_args():
    with pytest.raises(ValueError, match="point-major shape"):
        volume_fmm._normalize_source_fields(np.arange(12.0).reshape(4, 3), np.float64, expected_length=4, field_name="src_weights")
    with pytest.raises(TypeError, match="legacy interpolation arguments"):
        mesh_interp.interpolate_volume_potential(
            target_points=[np.array([0.0])], traversal=None, wrangler=None,
            potential=np.array([0.0]), dim=1, tree=SimpleNamespace(coord_dtype=np.float64),
            queue=None, q_order=1, dtype=np.float64, use_numpy_interpolation=True,
        )


def test_interpolation_lookup_tol_and_box_mode_to_source_ids(monkeypatch):
    t64 = SimpleNamespace(coord_dtype=np.float64, root_extent=1.0, nlevels=1)
    assert mesh_interp._compute_interpolation_lookup_tol(t64, 1e-12) == pytest.approx(1e-12)
    t32 = SimpleNamespace(coord_dtype=np.float32, root_extent=1.0e8, nlevels=20)
    assert mesh_interp._compute_interpolation_lookup_tol(t32, 1e-12) == pytest.approx(
        min(64.0 * np.finfo(np.float32).eps * 1e8, 0.25 * (1e8 / (1 << 19)))
    )
    t_no_lev = SimpleNamespace(coord_dtype=np.float64, root_extent=2.0)
    assert mesh_interp._compute_interpolation_lookup_tol(t_no_lev, 1e-12) == pytest.approx(
        max(1e-12, 64.0 * np.finfo(np.float64).eps * 2.0)
    )

    monkeypatch.setattr(cl.array, "to_device", lambda q, ary: ary)

    def _make_1box_tree(sx, sy, dtype):
        srcs = np.empty(2, dtype=object)
        srcs[0], srcs[1] = _FakeArray(np.array(sx, dtype=dtype)), _FakeArray(np.array(sy, dtype=dtype))
        return SimpleNamespace(
            dimensions=2, root_extent=dtype(1.0),
            box_target_starts=_FakeArray([0]), box_target_counts_cumul=_FakeArray([4]),
            box_levels=_FakeArray([0]), box_centers=_FakeArray(np.array([[0.5], [0.5]], dtype=dtype)),
            sources=srcs,
        )

    trav = SimpleNamespace(target_boxes=_FakeArray([0]))
    with pytest.raises(ValueError, match="could not build mode-to-source ids"):
        mesh_interp._build_box_mode_to_source_ids(
            _make_1box_tree([0.0, 0.0, 1.0, 0.9], [0.0, 1.0, 0.0, 1.0], np.float64),
            trav, 2, np.array([0.0, 1.0], dtype=np.float64), queue=None,
        )
    d = np.float32(5e-7)
    m2s = mesh_interp._build_box_mode_to_source_ids(
        _make_1box_tree([d, d, 1 - d, 1 - d], [d, 1 - d, d, 1 - d], np.float32),
        trav, 2, np.array([0.0, 1.0], dtype=np.float32), queue=None,
    )
    np.testing.assert_array_equal(m2s, np.arange(4, dtype=np.int32))


@pytest.mark.parametrize("device_t2s", [False, True])
def test_build_source_only_wrangler(monkeypatch, device_t2s):
    from volumential.fmm import sumpy as fmm_sumpy

    monkeypatch.setattr("boxtree.array_context.PyOpenCLArrayContext", lambda q: SimpleNamespace(queue=q))
    monkeypatch.setattr("boxtree.traversal.FMMTraversalBuilder", lambda a: (lambda a2, st: (SimpleNamespace(tree=st), None)))
    source_tree = SimpleNamespace(ntargets=3) if device_t2s else object()
    monkeypatch.setattr(fmm_sumpy, "_clone_source_side_tree_as_targets", lambda tree, q: source_tree)

    class _MockW:
        build_source_only_context = fmm_sumpy.FPNDSumpyExpansionWrangler.build_source_only_context

        def __init__(self, **kw):
            if kw:
                self.__dict__.update(kw)
                return
            self.tree_indep = object()
            self.near_field_table = object()
            self.dtype = np.float64
            self.quad_order = 4
            self.potential_kind = 1
            self.source_extra_kwargs = {"s": 2.0}
            self.kernel_extra_kwargs = {"k": 3.0}
            t2s = _FakeArray([9, 8, 7]) if device_t2s else np.array([0, 1], dtype=np.int32)
            self.self_extra_kwargs = {"exclude_self": True, "target_to_source": t2s}
            self.list1_extra_kwargs = {"case_encoding_bias": 1e-10}
            self.level_orders = (4, 5)
            self.translation_classes_data = object()
            self.preprocessed_mpole_dtype = np.float32

    wr = _MockW()
    st, sw = wr.build_source_only_context(SimpleNamespace(tree=object()), queue=object())
    assert st.tree is source_tree
    assert sw.self_extra_kwargs is not wr.self_extra_kwargs
    if device_t2s:
        np.testing.assert_array_equal(sw.self_extra_kwargs["target_to_source"], np.arange(3, dtype=np.int32))
    else:
        np.testing.assert_array_equal(sw.self_extra_kwargs["target_to_source"], wr.self_extra_kwargs["target_to_source"])
        assert sw.translation_classes_data is wr.translation_classes_data


def _probe_tree(usrc, utgt, scoords, tcoords):
    fields = dict(
        sources_are_targets=False, nsources=len(usrc), ntargets=len(usrc),
        user_source_ids=_FakeArray(np.array(usrc, dtype=np.int32)),
        user_target_ids=None if utgt is None else _FakeArray(np.array(utgt, dtype=np.int32)),
    )
    if scoords is None:
        return SimpleNamespace(**fields)
    dim = len(scoords)
    s, t = np.empty(dim, dtype=object), np.empty(dim, dtype=object)
    for ax in range(dim):
        s[ax], t[ax] = _FakeArray(np.array(scoords[ax], dtype=np.float64)), _FakeArray(np.array(tcoords[ax], dtype=np.float64))
    return SimpleNamespace(dimensions=dim, sources=s, targets=t, **fields)


_C2D = ([0.2, -0.5, 0.8, 0.1], [1.5, -0.2, 0.3, 1.2])
_C2D_PERT = ([0.2, -0.5, 0.8, 0.1], [1.5, -0.2, 0.3, 1.25])


@pytest.mark.parametrize(
    ("usrc", "utgt", "sc", "tc", "expected"),
    [
        ([2, 0, 3, 1], [2, 0, 3, 1], _C2D, _C2D, True),
        ([2, 0, 3, 1], [2, 0, 3, 1], _C2D, _C2D_PERT, False),
        ([0, 1, 2, 3], [3, 2, 1, 0], None, None, False),
        ([2, 0, 3, 1], [14, 12, 15, 13], _C2D, _C2D, True),
        ([0, 1, 2], None, ([0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]), ([0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]), True),
    ],
)
def test_coincident_source_target_detection(usrc, utgt, sc, tc, expected):
    assert bool(volume_fmm._looks_like_coincident_source_target_setup(_probe_tree(usrc, utgt, sc, tc), None)) is expected


def test_maybe_guard_coincident_tree_warns_once_and_strict_raises(caplog, monkeypatch):
    tree = _probe_tree([0, 1, 2], [0, 1, 2], ([0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]), ([0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]))
    monkeypatch.delenv("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE", raising=False)
    monkeypatch.setattr(volume_fmm, "_COINCIDENT_TREE_WARNING_EMITTED", False)
    with caplog.at_level(logging.WARNING):
        assert volume_fmm._maybe_guard_coincident_source_target_tree(tree, None)
        assert volume_fmm._maybe_guard_coincident_source_target_tree(tree, None)
    assert sum("targets=None" in r.getMessage() for r in caplog.records) == 1

    monkeypatch.setenv("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE", "1")
    with pytest.raises(ValueError, match="targets=None"):
        volume_fmm._maybe_guard_coincident_source_target_tree(tree, None)


def test_treebuilder_targets_none_sets_sources_are_targets(fp64_queue):
    from boxtree import TreeBuilder
    from boxtree.array_context import PyOpenCLArrayContext

    actx = PyOpenCLArrayContext(fp64_queue)
    pts = np.array([[-0.25, -0.25, 0.25, 0.25], [-0.25, 0.25, -0.25, 0.25]], dtype=np.float64)
    src = obj_array_1d([cl.array.to_device(fp64_queue, pts[i]) for i in range(2)])
    tree, _ = TreeBuilder(actx)(actx, particles=src, targets=None, max_particles_in_box=4)
    assert tree.sources_are_targets


def test_list1_scaling_policies_and_source_kernel_derivation():
    from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative, HelmholtzKernel, LaplaceKernel

    from volumential.kernels.symmetry import (
        _derive_source_kernels_from_target_kernels,
        get_kernel_scaling_policy,
    )

    with pytest.raises(RuntimeError, match="infer_kernel_scaling is unsupported"):
        get_kernel_scaling_policy(HelmholtzKernel(3), 1, {"infer_kernel_scaling": True})

    p_per = get_kernel_scaling_policy(HelmholtzKernel(3), 3)
    assert p_per.mode == "per_level_tables" and not p_per.single_table_scaling_supported and "sbox_level" in p_per.table_level_code

    p_fix = get_kernel_scaling_policy(HelmholtzKernel(3), 1)
    assert p_fix.mode == "fixed_single_table" and p_fix.table_level_code == "0.0"

    p_lap2 = get_kernel_scaling_policy(LaplaceKernel(2), 1)
    assert p_lap2.mode == "canonical_single_table" and "log(sbox_extent / table_root_extent)" in p_lap2.displacement_code

    p_cust = get_kernel_scaling_policy(
        HelmholtzKernel(3),
        1,
        {"kernel_scaling_code": "2 * BOX_extent", "kernel_displacement_code": "BOX_level"},
    )
    assert p_cust.mode == "custom_single_table" and p_cust.scaling_code == "2 * sbox_extent" and p_cust.displacement_code == "sbox_level"

    for dim in (2, 3):
        for knl in (AxisTargetDerivative(0, LaplaceKernel(dim)), AxisSourceDerivative(1, LaplaceKernel(dim))):
            pol = get_kernel_scaling_policy(knl, 1)
            assert "".join(pol.scaling_code.split()) == "sbox_extent/table_root_extent"
            assert "".join(pol.displacement_code.split()) == "0.0"

    base = LaplaceKernel(3)
    (sk,) = _derive_source_kernels_from_target_kernels([AxisTargetDerivative(1, AxisSourceDerivative(0, base))])
    assert isinstance(sk, AxisSourceDerivative) and sk.axis == 0 and sk.inner_kernel == base
    (sk2,) = _derive_source_kernels_from_target_kernels([AxisTargetDerivative(2, base)])
    assert sk2 == base
    sks = _derive_source_kernels_from_target_kernels([AxisTargetDerivative(2, base), AxisTargetDerivative(1, AxisSourceDerivative(0, base))], require_single=False)
    assert len(sks) == 2 and sks[0] == base and isinstance(sks[1], AxisSourceDerivative)
    with pytest.raises(ValueError, match="share a single source-side kernel"):
        _derive_source_kernels_from_target_kernels([base, AxisSourceDerivative(1, base)])


# }}}

# {{{ Driver unit tests (stage order, permutation, finite check, multi-source, FMMLib direct)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_nonfinite_device_check_reads_back_a_bounded_reduction(
    fp64_queue, dtype, monkeypatch
):
    # The check reduces on the device and reads back one count per device
    # block, at most a few hundred values, never the values it checks.
    #
    # The sizes are recorded here and asserted after the checks, not inside
    # the patched ``get``: a failing ``assert`` there makes pytest's report
    # call ``repr`` on the array, pyopencl's ``repr`` calls ``get`` -- the
    # patched one, which fails again -- and at ``-vv`` (unlimited reprs) the
    # nested reports grow until the process exhausts the machine's memory.
    orig_get = cl.array.Array.get
    readback_sizes = []

    def _recording_get(array, *args, **kwargs):
        readback_sizes.append(int(array.size))
        return orig_get(array, *args, **kwargs)

    monkeypatch.setattr(cl.array.Array, "get", _recording_get)
    n_checked = 4096
    data = np.ones(n_checked + 1, dtype=dtype)
    for invalid in (None, np.inf, -np.inf, np.nan):
        if invalid is not None:
            data[-1] = complex(1, invalid) if data.dtype.kind == "c" else invalid
        dev = cl.array.to_device(fp64_queue, data)
        assert volume_fmm._contains_nonfinite(dev[1:]) == (invalid is not None)
    assert not volume_fmm._contains_nonfinite(dev[:0])

    assert readback_sizes, "the check read nothing back from the device"
    assert max(readback_sizes) <= n_checked // 8, readback_sizes


def test_driver_superposition_permutation_guards_and_stage_order(monkeypatch):
    # 1) Multi-source list1_only superposition
    class _SumW(_StubWrangler):
        def form_multipoles(self, *a): raise AssertionError("unexpected P2M")
        def eval_direct(self, tb, st, li, coefs): return np.array([np.sum(coefs)], dtype=self.dtype), None

    s0, s1 = np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])
    sw = obj_array_1d([s0, s1])
    timing = {}
    res = volume_fmm.drive_volume_fmm(_empty_traversal(), _SumW(), sw, sw, list1_only=True, exclude_list1=True, timing_data=timing)
    assert np.isnan(timing["eval_direct"])
    np.testing.assert_allclose(res[0] if getattr(res, "dtype", None) == object else res, [66.0])

    # 2) Mismatched field counts & disallowed legacy kwarg
    with pytest.raises(ValueError, match="same field count"):
        volume_fmm.drive_volume_fmm(_empty_traversal(3, 3), _StubWrangler(), sw, s0)
    with pytest.raises(TypeError, match="allow_list1_p2p_fallback"):
        volume_fmm.drive_volume_fmm(_empty_traversal(1, 1, sources_are_targets=True), _StubWrangler(), np.ones(1), np.ones(1), allow_list1_p2p_fallback=True)

    # 3) Source permutation applied to src_func (not target permutation)
    class _PermW(_StubWrangler):
        def __init__(self):
            self.smap = np.array([2, 0, 1], dtype=np.int32)
            self.reordered_src_func = None
        def reorder_sources(self, ary): return np.asarray(ary)[self.smap]
        def reorder_targets(self, ary): raise AssertionError("wrong permutation")
        def eval_direct(self, tb, st, li, coefs):
            self.reordered_src_func = np.asarray(coefs).copy()
            return np.array([np.sum(coefs)]), None

    pw = _PermW()
    res_p = volume_fmm.drive_volume_fmm(_empty_traversal(3, 5), pw, np.array([1.0, 2.0, 4.0]), np.array([10.0, 20.0, 40.0]), list1_only=True)
    np.testing.assert_allclose(pw.reordered_src_func, [40.0, 10.0, 20.0])
    np.testing.assert_allclose(res_p, [70.0])

    # 4) Nonfinite check raises
    class _NanW(_StubWrangler):
        def eval_direct(self, *a): return np.array([np.nan, 1.0]), None

    with pytest.raises(RuntimeError, match="non-finite values"):
        volume_fmm.drive_volume_fmm(_empty_traversal(3, 2, sources_are_targets=True), _NanW(), s0, s0, list1_only=True, check_finite=True)

    # 5) Multi-source full sumpy path rejected
    from volumential.fmm.sumpy import FPNDSumpyExpansionWrangler

    class _MockSumpy(_StubWrangler):
        validate_source_fields = FPNDSumpyExpansionWrangler.validate_source_fields

    with pytest.raises(NotImplementedError, match="list1_only=True"):
        volume_fmm.drive_volume_fmm(_empty_traversal(), _MockSumpy(), sw, sw)


@pytest.mark.parametrize("exclude_list1", [False, True])
def test_volume_fmm_full_and_far_stage_order(exclude_list1, monkeypatch):
    class _Trav:
        tree = SimpleNamespace(nsources=1, ntargets=1, sources_are_targets=True)
        def __getattr__(self, name): return None

    wr = _StubWrangler()
    calls = []

    def _stage(name, val):
        def _fn(*a):
            calls.append(name)
            return np.array([val]), None
        return _fn

    upward = ["form_multipoles", "coarsen_multipoles"]
    far = ["multipole_to_local", "eval_multipoles", "form_locals", "refine_locals", "eval_locals"]
    for name in upward + far:
        monkeypatch.setattr(wr, name, _stage(name, 1.0))
    monkeypatch.setattr(wr, "eval_direct", _stage("eval_direct", 3.0))
    res = volume_fmm.drive_volume_fmm(_Trav(), wr, np.ones(1), np.ones(1), reorder_sources=False, reorder_potentials=False, exclude_list1=exclude_list1)
    assert calls == upward + ([] if exclude_list1 else ["eval_direct"]) + far
    np.testing.assert_allclose(res, [2.0 if exclude_list1 else 5.0])


@pytest.mark.parametrize("noutputs", [1, 2])
def test_volume_fmm_direct_eval_accepts_fmmlib_plain_arrays(monkeypatch, noutputs):
    class _DummyP2P:
        def __init__(self, target_kernels, *a, **kw): self.nresults = len(target_kernels)
        def __call__(self, *a, **kw):
            base = np.array([4.0, 5.0, 6.0, 7.0])
            return tuple(base + i for i in range(self.nresults))

    from volumential.fmm.fmmlib import FPNDFMMLibExpansionWrangler

    class _MockFMMLib(_StubWrangler):
        validate_source_fields = FPNDFMMLibExpansionWrangler.validate_source_fields
        prepare_driver_inputs = FPNDFMMLibExpansionWrangler.prepare_driver_inputs

        def __init__(self):
            q = object()
            self.queue = q
            self.tree_indep = SimpleNamespace(target_kernels=tuple(object() for _ in range(noutputs)), exclude_self=False, _setup_actx=SimpleNamespace(queue=q))

    monkeypatch.setattr(cl.array, "to_device", lambda q, ary: ary)
    monkeypatch.setitem(sys.modules, "sumpy", SimpleNamespace(P2P=_DummyP2P))

    trav = _empty_traversal(3, 4, targets=np.zeros((1, 4)), sources=np.zeros((1, 3)))
    trav.get = lambda q: trav
    res = volume_fmm.drive_volume_fmm(trav, _MockFMMLib(), np.ones(3), np.array([1.0, 2.0, 3.0]), direct_evaluation=True, reorder_sources=False, reorder_potentials=False)
    expected = np.array([4.0, 5.0, 6.0, 7.0])
    if noutputs == 1:
        np.testing.assert_allclose(res, expected)
    else:
        assert len(res) == 2
        np.testing.assert_allclose(res[0], expected)
        np.testing.assert_allclose(res[1], expected + 1.0)


# }}}

# {{{ OpenCL timing


@pytest.mark.parametrize("profiled", [False, True])
def test_sumpy_timing_command_and_marker_span(ctx_factory, profiled):
    from volumential._runtime.device import SumpyTimingFuture

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE if profiled else 0)
    buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=1 << 18)
    evt = cl.enqueue_fill_buffer(queue, buf, np.uint32(42), 0, 4096)
    sec = SumpyTimingFuture(queue, [evt])()
    assert evt.command_execution_status == cl.command_execution_status.COMPLETE
    assert (sec == pytest.approx((evt.profile.end - evt.profile.start) * 1e-9)) if profiled else np.isnan(sec)

    start = cl.enqueue_marker(queue)
    fills = [cl.enqueue_fill_buffer(queue, buf, np.uint32(v), 0, 1 << 18) for v in range(3)]
    end = cl.enqueue_marker(queue)
    span = SumpyTimingFuture(queue, [], markers=(start, end))()
    assert end.command_execution_status == cl.command_execution_status.COMPLETE
    if profiled:
        assert span == pytest.approx((end.profile.end - start.profile.start) * 1e-9)
        assert span >= 1e-9 * sum(f.profile.end - f.profile.start for f in fills)
    else:
        assert np.isnan(span)


@pytest.fixture(scope="module")
def _timing_2d_setup(fp64_queue, shared_table_cache):
    """Shared adaptive 2D mesh, traversal, and table for stage timing tests."""
    from sumpy.kernel import LaplaceKernel

    ctx, queue = fp64_queue.context, fp64_queue
    q_order, center = 2, np.array([0.1, 0.07])
    mesh = mg.MeshGen2D(q_order, 4, -0.5, 0.5, queue=queue)
    half_sides = 0.5 * np.sqrt(mesh.get_cell_measures())
    gaps = np.maximum(np.abs(mesh.get_cell_centers() - center) - half_sides[:, None], 0)
    flags = np.zeros(mesh.boxtree.nboxes, dtype=bool)
    flags[mesh.boxtree.active_boxes.get()[np.hypot(*gaps.T) < 0.1]] = True
    mesh.boxtree.refine_and_coarsen(refine_flags=flags, coarsen_flags=np.zeros_like(flags))

    nodes = np.ascontiguousarray(mesh.get_q_points().T)
    _, q_weights, _, trav = mg.build_geometry_info(ctx, queue, 2, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * 2))
    assert sum(len(_to_host(lev.lists, queue)) for lev in trav.from_sep_smaller_by_level) > 0
    assert len(_to_host(trav.from_sep_bigger_lists, queue)) > 0

    tbl = shared_table_cache(2, "Laplace", q_order)
    src_h = np.exp(-40.0 * np.sum((nodes - center[:, None]) ** 2, axis=0))
    return dict(ctx=ctx, q_order=q_order, trav=trav, q_weights_h=q_weights.get(queue), tbl=tbl, src_h=src_h, knl=LaplaceKernel(2))


@pytest.mark.parametrize("profiled", [False, True])
def test_volume_fmm_far_field_stage_timing(_timing_2d_setup, profiled):
    ctx = _timing_2d_setup["ctx"]
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE if profiled else 0)
    trav = _timing_2d_setup["trav"]
    q_weights = cl.array.to_device(queue, _timing_2d_setup["q_weights_h"])
    wr = _make_sumpy_wrangler(ctx, queue, trav, _timing_2d_setup["tbl"], base_knl=_timing_2d_setup["knl"], q_order=_timing_2d_setup["q_order"], fmm_order=4)
    src = cl.array.to_device(queue, _timing_2d_setup["src_h"])
    timing = {}
    t0 = time.perf_counter()
    (pot,) = volume_fmm.drive_volume_fmm(trav, wr, src * q_weights, src, timing_data=timing)
    wall = time.perf_counter() - t0
    assert np.all(np.isfinite(pot.get(queue)))

    far_stages = ["form_multipoles", "coarsen_multipoles", "multipole_to_local", "eval_multipoles", "form_locals", "refine_locals", "eval_locals"]
    for stage in [*far_stages, "eval_direct"]:
        assert (np.isfinite(timing[stage]) and timing[stage] >= 0) if profiled else np.isnan(timing[stage])
    if profiled:
        assert sum(timing[s] for s in far_stages) <= wall


# }}}

# {{{ 2D Laplace adaptive / graded / direct-sum / calculus-patch accuracy


def test_volume_fmm_laplace_adaptive(fp64_queue, shared_table_cache):
    from sumpy.kernel import LaplaceKernel

    ctx, queue, q_order = fp64_queue.context, fp64_queue, 2
    alpha = 160.0 / np.sqrt(2.0)

    def _rhs(x):
        r2 = x[0] ** 2 + x[1] ** 2
        return -(4 * alpha**2 * r2 - 4 * alpha) * np.exp(-alpha * r2)

    mesh = mg.MeshGen2D(q_order, 3, -1.0, 1.0, queue=queue)
    for _ in range(100):
        if mesh.n_active_cells() >= 1000:
            break
        crtr = np.array([abs(_rhs(c) * m) for c, m in zip(mesh.get_cell_centers(), mesh.get_cell_measures(), strict=True)])
        mesh.update_mesh(crtr, 0.2, 0.5)

    nodes = np.ascontiguousarray(mesh.get_q_points().T)
    _, qwts, _, trav = mg.build_geometry_info(ctx, queue, 2, q_order, mesh, bbox=np.array([[-1.0, 1.0]] * 2))
    from volumential.tables.table import DuffyBuildConfig

    tbl = shared_table_cache(
        2, "Laplace", q_order, queue=queue,
        build_config=DuffyBuildConfig(regular_quad_order=max(8, 4 * q_order), radial_quad_order=max(21, 10 * q_order)),
    )
    wr = _make_sumpy_wrangler(ctx, queue, trav, tbl, base_knl=LaplaceKernel(2), q_order=q_order, fmm_order=15)
    src = cl.array.to_device(queue, _rhs(nodes))
    (pot,) = volume_fmm.drive_volume_fmm(trav, wr, src * qwts, src)
    exact = np.exp(-alpha * (nodes[0] ** 2 + nodes[1] ** 2))
    max_err = float(np.nanmax(np.abs(exact - pot.get(queue))))
    assert np.isfinite(max_err) and max_err < 1e-3


@pytest.mark.parametrize(
    ("q_order", "fmm_order", "max_bound", "rel_l2_bound"),
    [(6, 15, 3e-6, 1e-6), (8, 25, 2.5e-9, 1e-9)],
)
def test_volume_fmm_laplace_graded_tree_matches_exact_solution(
    fp64_queue, shared_table_cache, q_order, fmm_order, max_bound, rel_l2_bound
):
    from sumpy.kernel import LaplaceKernel

    ctx, queue = fp64_queue.context, fp64_queue
    gaussians = ((1.0, 160.0, np.array([-0.05, -0.03])), (0.5, 1600.0, np.array([0.1, 0.07])))

    mesh = mg.MeshGen2D(q_order, 5, -0.5, 0.5, queue=queue)
    for _ in range(2):
        hs = 0.5 * np.sqrt(mesh.get_cell_measures())
        gaps = np.maximum(np.abs(mesh.get_cell_centers() - gaussians[1][2]) - hs[:, None], 0)
        flags = np.zeros(mesh.boxtree.nboxes, dtype=bool)
        flags[mesh.boxtree.active_boxes.get()[np.hypot(*gaps.T) < 0.12]] = True
        mesh.boxtree.refine_and_coarsen(refine_flags=flags, coarsen_flags=np.zeros_like(flags))
    assert set(np.unique(mesh._leaf_levels()).tolist()) == {4, 5, 6}

    nodes = np.ascontiguousarray(mesh.get_q_points().T)
    _, qwts, tree, trav = mg.build_geometry_info(ctx, queue, 2, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * 2))
    assert sum(len(_to_host(lev.lists, queue)) for lev in trav.from_sep_smaller_by_level) > 0
    assert len(_to_host(trav.from_sep_bigger_lists, queue)) > 0

    from volumential.tables.table import DuffyBuildConfig

    tbl = shared_table_cache(
        2, "Laplace", q_order, queue=queue,
        build_config=DuffyBuildConfig(regular_quad_order=max(8, 4 * q_order), radial_quad_order=max(21, 10 * q_order)),
    )
    wr = _make_sumpy_wrangler(ctx, queue, trav, tbl, base_knl=LaplaceKernel(2), q_order=q_order, fmm_order=fmm_order)
    density = sum(
        -(4 * a**2 * np.sum((nodes - c[:, None]) ** 2, axis=0) - 4 * a) * amp * np.exp(-a * np.sum((nodes - c[:, None]) ** 2, axis=0))
        for amp, a, c in gaussians
    )
    src = cl.array.to_device(queue, density)
    (pot,) = volume_fmm.drive_volume_fmm(trav, wr, src * qwts, src)

    ref = sum(amp * np.exp(-a * np.sum((nodes - c[:, None]) ** 2, axis=0)) for amp, a, c in gaussians)
    err = pot.get(queue) - ref
    w = qwts.get(queue)
    pde_max_bound = max(max_bound, 6e-9) if q_order == 8 else max_bound
    pde_rel_bound = max(rel_l2_bound, 2.5e-9) if q_order == 8 else rel_l2_bound
    assert float(np.max(np.abs(err))) < pde_max_bound
    assert float(np.sqrt(np.sum(w * err**2) / np.sum(w * ref**2))) < pde_rel_bound


def test_volume_fmm_far_field_matches_direct_sum_with_leaf_colleagues(fp64_queue, shared_table_cache):
    from sumpy.kernel import LaplaceKernel

    ctx, queue, q_order, fmm_order = fp64_queue.context, fp64_queue, 4, 20
    point = np.array([0.1, 0.07])
    mesh = mg.MeshGen2D(q_order, 4, -0.5, 0.5, queue=queue)
    for _ in range(2):
        hs = 0.5 * np.sqrt(mesh.get_cell_measures())
        (ileaf,) = np.flatnonzero(np.all(np.abs(mesh.get_cell_centers() - point) < hs[:, None], axis=1))
        flags = np.zeros(mesh.boxtree.nboxes, dtype=bool)
        flags[mesh.boxtree.active_boxes.get()[ileaf]] = True
        mesh.boxtree.refine_and_coarsen(refine_flags=flags, coarsen_flags=np.zeros_like(flags))

    nodes = np.ascontiguousarray(mesh.get_q_points().T)
    _, qwts, tree, trav = mg.build_geometry_info(ctx, queue, 2, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * 2))
    is_leaf = np.all(_to_host(tree.box_child_ids, queue)[:, : tree.nboxes] == 0, axis=0)
    leaves = np.flatnonzero(is_leaf)
    usrc, bstarts, bcounts = _to_host(tree.user_source_ids, queue), _to_host(tree.box_source_starts, queue), _to_host(tree.box_source_counts_nonchild, queue)
    node_box = np.full(nodes.shape[1], -1)
    for ib in leaves:
        node_box[usrc[bstarts[ib] : bstarts[ib] + bcounts[ib]]] = ib

    charges = np.random.default_rng(17).uniform(0.5, 1.5, nodes.shape[1])
    wcharges = charges * qwts.get(queue)
    centers, sizes = _to_host(tree.box_centers, queue), tree.root_extent / 2.0 ** _to_host(tree.box_levels, queue)
    tboxes, l1s, l1l = _to_host(trav.target_boxes, queue), _to_host(trav.neighbor_source_boxes_starts, queue), _to_host(trav.neighbor_source_boxes_lists, queue)
    far_direct = np.full(nodes.shape[1], np.nan)
    for itb, tb in enumerate(tboxes):
        gaps = np.max(np.abs(centers[:, leaves] - centers[:, tb, None]) - (sizes[leaves] + sizes[tb]) / 2, axis=0)
        near = leaves[gaps < sizes[leaves].min() / 2]
        assert np.array_equal(np.sort(l1l[l1s[itb] : l1s[itb + 1]]), near)
        tmask, smask = node_box == tb, ~np.isin(node_box, near)
        dist = np.sqrt(np.sum((nodes[:, tmask, None] - nodes[:, None, smask]) ** 2, axis=0))
        far_direct[tmask] = (-np.log(dist) / (2 * np.pi)) @ wcharges[smask]

    from volumential.tables.table import DuffyBuildConfig

    tbl = shared_table_cache(
        2, "Laplace", q_order, queue=queue,
        build_config=DuffyBuildConfig(regular_quad_order=max(8, 4 * q_order), radial_quad_order=max(21, 10 * q_order)),
    )
    wr1 = _make_sumpy_wrangler(ctx, queue, trav, tbl, base_knl=LaplaceKernel(2), q_order=q_order, fmm_order=fmm_order, list4_upsampling=1)
    (far_fmm,) = volume_fmm.drive_volume_fmm(trav, wr1, cl.array.to_device(queue, wcharges), cl.array.to_device(queue, charges), exclude_list1=True)
    assert float(np.max(np.abs(far_fmm.get(queue) - far_direct)) / np.max(np.abs(far_direct))) < 1e-9

    # Upsampled List 4 changes only the List 4 contribution.
    wr_up = _make_sumpy_wrangler(ctx, queue, trav, tbl, base_knl=LaplaceKernel(2), q_order=q_order, fmm_order=fmm_order)
    assert wr_up.list4_upsampling > 1
    (far_up,) = volume_fmm.drive_volume_fmm(trav, wr_up, cl.array.to_device(queue, wcharges), cl.array.to_device(queue, charges), exclude_list1=True)

    def _l4_only(w):
        w_ord = obj_array_1d([w.reorder_sources(cl.array.to_device(queue, wcharges))])
        loc, _ = w.form_locals(trav.level_start_target_or_target_parent_box_nrs, trav.target_or_target_parent_boxes, trav.from_sep_bigger_starts, trav.from_sep_bigger_lists, w_ord)
        loc, _ = w.refine_locals(trav.level_start_target_or_target_parent_box_nrs, trav.target_or_target_parent_boxes, loc)
        pots, _ = w.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc)
        return w.finalize_potentials(w.reorder_potentials(pots))[0].get(queue)

    l4_pt = _l4_only(wr1)
    l4_diff = _l4_only(wr_up) - l4_pt
    change = far_up.get(queue) - far_fmm.get(queue)
    scale = float(np.max(np.abs(far_direct)))
    assert float(np.max(np.abs(l4_diff))) > 1e-8 * scale
    assert float(np.max(np.abs(change - l4_diff))) / scale < 1e-13
    assert np.all(change[l4_pt == 0] == 0)


@pytest.mark.parametrize("bbox_radius", [1.0, 1.3])
def test_volume_fmm_calculus_patch_matches_source_density(fp64_queue, shared_table_cache, bbox_radius):
    from sumpy.kernel import LaplaceKernel
    from sumpy.point_calculus import CalculusPatch

    ctx, queue, q_order = fp64_queue.context, fp64_queue, 4
    r = float(bbox_radius)
    mesh = mg.MeshGen2D(q_order, 4 if r <= 1.0 else 5, a=-r, b=r, queue=queue)
    nodes, weights, _, traversal = mg.build_geometry_info(ctx, queue, 2, q_order, mesh, a=-r, b=r)
    patch = CalculusPatch(center=[0.0, 0.0], h=0.36, order=7)
    ptgts = obj_array_1d([cl.array.to_device(queue, np.ascontiguousarray(c)) for c in (patch.x, patch.y)])
    rho_fn = lambda x, y: np.exp(0.3 * x - 0.2 * y) * np.cos(0.8 * x + 0.6 * y)  # noqa: E731
    src = cl.array.to_device(queue, np.ascontiguousarray(rho_fn(nodes[0].get(queue), nodes[1].get(queue))))
    from volumential.tables.table import DuffyBuildConfig

    tbl = shared_table_cache(
        2, "Laplace", q_order, queue=queue,
        build_config=DuffyBuildConfig(regular_quad_order=max(8, 4 * q_order), radial_quad_order=max(21, 10 * q_order)),
    )
    wr = _make_sumpy_wrangler(ctx, queue, traversal, tbl, base_knl=LaplaceKernel(2), q_order=q_order, fmm_order=15, exclude_self=False)
    (u_src,) = volume_fmm.drive_volume_fmm(traversal, wr, src * weights, src)
    u_patch = mesh_interp.interpolate_volume_potential(ptgts, traversal, wr, u_src).get(queue)
    rho_patch = rho_fn(patch.x, patch.y)
    assert float(np.linalg.norm(-patch.laplace(u_patch) - rho_patch) / np.linalg.norm(rho_patch)) < 5e-4
    gc.collect()


# }}}

# {{{ 3D Laplace & Helmholtz runners and regression tests (fast + full_accuracy)


def _helmholtz_profile_3d(x, y, z):
    # The residual bounds of the Helmholtz PDE test hold for this source. The
    # residual is mostly the error of interpolating the potential from the
    # nodes, so another source needs other bounds: with the exact potential at
    # the nodes, the ratio of the q = 3 to the q = 2 residual is 0.10 here.
    amp = np.exp(-14.0 * ((x + 0.1) ** 2 + (y - 0.08) ** 2 + (z + 0.06) ** 2))
    return amp * (1.0 + 0.35j * np.cos(0.9 * x - 0.5 * y + 0.3 * z))


def _run_3d_case(
    queue,
    table,
    *,
    q_order,
    nlevels,
    fmm_order,
    kernel="laplace",
    wave_number=6.0,
    out_knl=None,
    alpha=80.0,
    split_targets=False,
    tree_mode="mesh_aligned",
    list1_only=False,
    exclude_list1=False,
    const_density=False,
):
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel

    ctx = queue.context
    mesh = mg.MeshGen3D(q_order, nlevels, -0.5, 0.5, queue=queue)
    if tree_mode == "treebuilder":
        from boxtree import TreeBuilder
        from boxtree.array_context import PyOpenCLArrayContext
        from boxtree.traversal import FMMTraversalBuilder

        pts_h = np.ascontiguousarray(mesh.get_q_points())
        pts_t = np.ascontiguousarray(pts_h.T)
        src_pts = obj_array_1d([cl.array.to_device(queue, pts_t[i]) for i in range(3)])
        qwts = cl.array.to_device(queue, np.ascontiguousarray(mesh.get_q_weights()))
        actx = PyOpenCLArrayContext(queue)
        tree, _ = TreeBuilder(actx)(actx, particles=src_pts, targets=src_pts if split_targets else None, max_particles_in_box=q_order**3 * 8 - 1, kind="adaptive-level-restricted")
        trav, _ = FMMTraversalBuilder(actx)(actx, tree)
        coords = pts_t
    else:
        qpts, qwts, tree, trav = mg.build_geometry_info(ctx, queue, 3, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * 3))
        coords = np.array([c.get(queue) for c in qpts])
        if split_targets:
            from boxtree.array_context import PyOpenCLArrayContext
            from boxtree.traversal import FMMTraversalBuilder

            from volumential.fmm.sumpy import _clone_source_side_tree_as_targets

            st = _clone_source_side_tree_as_targets(tree, queue)
            assert st is not None
            tree = replace(st, sources_are_targets=False)
            actx = PyOpenCLArrayContext(queue)
            trav, _ = FMMTraversalBuilder(actx)(actx, tree)

    x, y, z = coords
    r2 = x * x + y * y + z * z
    if kernel == "helmholtz":
        base_knl = HelmholtzKernel(3)
        dtype = np.complex128
        src_host = _helmholtz_profile_3d(x, y, z).astype(np.complex128)
        k_extra = {base_knl.helmholtz_k_name: wave_number}
    else:
        base_knl = LaplaceKernel(3)
        dtype = np.float64
        src_host = np.ones_like(x) if const_density else (6.0 * alpha - 4.0 * alpha**2 * r2) * np.exp(-alpha * r2)
        k_extra = {}

    src_dev = cl.array.to_device(queue, np.ascontiguousarray(src_host))
    wr = _make_sumpy_wrangler(
        ctx, queue, trav, table, base_knl=base_knl,
        out_knls=[out_knl] if out_knl is not None else [base_knl],
        q_order=q_order, fmm_order=fmm_order, dtype=dtype, kernel_extra_kwargs=k_extra,
    )
    timing = {}
    (pot,) = volume_fmm.drive_volume_fmm(
        trav, wr, src_dev * qwts, src_dev, list1_only=list1_only, exclude_list1=exclude_list1, timing_data=timing
    )
    exact = np.exp(-alpha * r2)
    rel_l2 = float(np.linalg.norm(pot.get(queue) - exact) / np.linalg.norm(exact)) if kernel == "laplace" and not const_density else np.nan
    return dict(
        traversal=trav, wrangler=wr, potentials=pot, source_vals=src_dev, source_weights=qwts,
        coords=coords, tree_sources_are_targets=bool(tree.sources_are_targets),
        root_extent=float(tree.root_extent), rel_l2=rel_l2, timing=timing,
    )


def _get_helmholtz_3d_tables(shared_table_cache, queue, q_order, wave_number, max_level):
    from sumpy.kernel import HelmholtzKernel

    from volumential.tables.table import DuffyBuildConfig

    reg_q, rad_q = (6, 21) if q_order <= 2 else (8, 31)
    cfg = DuffyBuildConfig(regular_quad_order=reg_q, radial_quad_order=rad_q)
    return [
        shared_table_cache(
            3, "Helmholtz", q_order, lev, dtype=np.complex128, queue=queue,
            sumpy_knl=HelmholtzKernel(3), build_config=cfg, k=wave_number,
        )
        for lev in range(max_level + 1)
    ]


def test_volume_fmm_strict_guard_rejects_split_tree_source_nodes(fp64_queue, shared_table_cache, monkeypatch):
    from volumential.tables.table import DuffyBuildConfig

    tbl = shared_table_cache(
        3, "Laplace", 2, queue=fp64_queue,
        build_config=DuffyBuildConfig(regular_quad_order=2, radial_quad_order=4),
    )
    monkeypatch.setenv("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE", "1")
    with pytest.raises(ValueError, match="targets=None"):
        _run_3d_case(fp64_queue, tbl, q_order=2, nlevels=2, fmm_order=8, split_targets=True, tree_mode="treebuilder")


def test_volume_fmm_3d_helmholtz_single_table_level_mismatch_raises(fp64_queue, shared_table_cache):
    from sumpy.kernel import HelmholtzKernel
    from volumential.tables.table import DuffyBuildConfig

    tbl0 = shared_table_cache(
        3, "Helmholtz", 2, 0, dtype=np.complex128, queue=fp64_queue,
        sumpy_knl=HelmholtzKernel(3),
        build_config=DuffyBuildConfig(regular_quad_order=2, radial_quad_order=4),
        k=6.0,
    )
    with pytest.raises(RuntimeError, match="Single near-field table level mismatch"):
        _run_3d_case(fp64_queue, tbl0, q_order=2, nlevels=2, fmm_order=10, kernel="helmholtz", wave_number=6.0)


@pytest.mark.full_accuracy
def test_volume_fmm_split_tree_auto_interpolation_matches_manual_backends(fp64_queue, shared_table_cache):
    from boxtree.area_query import AreaQueryBuilder
    from boxtree.array_context import PyOpenCLArrayContext

    tbl = shared_table_cache(3, "Laplace", 2, queue=fp64_queue)
    case = _run_3d_case(fp64_queue, tbl, q_order=2, nlevels=3, fmm_order=12, split_targets=True)
    assert not case["tree_sources_are_targets"]
    trav, wr = case["traversal"], case["wrangler"]

    st, sw = wr.build_source_only_context(trav, fp64_queue)
    assert st.tree.sources_are_targets
    (src_pot_tree,) = volume_fmm.drive_volume_fmm(
        st, sw, case["source_vals"] * case["source_weights"], case["source_vals"],
        reorder_potentials=False, auto_interpolate_targets=False,
    )
    kw = {"potential_in_tree_order": True, "use_mode_to_source_ids": True}
    p_def = mesh_interp.interpolate_volume_potential(trav.tree.targets, trav, wr, src_pot_tree, **kw)
    actx = PyOpenCLArrayContext(fp64_queue)
    aq, _ = AreaQueryBuilder(actx)(actx, trav.tree, trav.tree.targets, cl.array.to_device(fp64_queue, np.full(trav.tree.ntargets, 1e-12, dtype=trav.tree.coord_dtype)))
    p_pre = mesh_interp.interpolate_volume_potential(
        trav.tree.targets, trav, wr, src_pot_tree,
        leaves_near_ball_starts=aq.leaves_near_ball_starts, leaves_near_ball_lists=aq.leaves_near_ball_lists, **kw,
    )

    def _to_user(p):
        return wr.finalize_potentials(wr.reorder_potentials(obj_array_1d([p])))[0].get(fp64_queue)

    auto_h, def_h, pre_h = case["potentials"].get(fp64_queue), _to_user(p_def), _to_user(p_pre)
    np.testing.assert_allclose(def_h, pre_h, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(auto_h, def_h, rtol=1e-11, atol=1e-11)


@pytest.mark.full_accuracy
def test_volume_fmm_3d_gaussian_and_calculus_patch_convergence(fp64_queue, shared_table_cache):
    from sumpy.point_calculus import CalculusPatch

    tbl = shared_table_cache(3, "Laplace", 3, queue=fp64_queue)
    coarse = _run_3d_case(fp64_queue, tbl, q_order=3, nlevels=3, fmm_order=12, alpha=80.0)
    fine = _run_3d_case(fp64_queue, tbl, q_order=3, nlevels=4, fmm_order=12, alpha=80.0)
    ratio = fine["rel_l2"] / coarse["rel_l2"]
    assert ratio < 0.2 and -np.log2(ratio) > 2.0

    # Calculus-patch PDE residual check
    c20 = _run_3d_case(fp64_queue, tbl, q_order=3, nlevels=3, fmm_order=12, alpha=20.0)
    f20 = _run_3d_case(fp64_queue, tbl, q_order=3, nlevels=4, fmm_order=12, alpha=20.0)
    patch = CalculusPatch(center=[0.0, 0.0, 0.0], h=0.3, order=5)
    ptgts = obj_array_1d([cl.array.to_device(fp64_queue, np.ascontiguousarray(c)) for c in (patch.x, patch.y, patch.z)])
    r2 = patch.x**2 + patch.y**2 + patch.z**2
    rho_p = (120.0 - 1600.0 * r2) * np.exp(-20.0 * r2)
    res_c = float(np.linalg.norm(-patch.laplace(mesh_interp.interpolate_volume_potential(ptgts, c20["traversal"], c20["wrangler"], c20["potentials"]).get(fp64_queue)) - rho_p) / np.linalg.norm(rho_p))
    res_f = float(np.linalg.norm(-patch.laplace(mesh_interp.interpolate_volume_potential(ptgts, f20["traversal"], f20["wrangler"], f20["potentials"]).get(fp64_queue)) - rho_p) / np.linalg.norm(rho_p))
    assert res_f < 0.7 * res_c and res_f < 0.2


@pytest.mark.full_accuracy
def test_volume_fmm_3d_helmholtz_pde_residual_and_multilevel(fp64_queue, shared_table_cache):
    from sumpy.point_calculus import CalculusPatch

    k_val = 6.0
    patch = CalculusPatch(center=[0.0, 0.0, 0.0], h=0.28, order=5)
    ptgts = obj_array_1d([cl.array.to_device(fp64_queue, np.ascontiguousarray(c)) for c in (patch.x, patch.y, patch.z)])
    rho_p = _helmholtz_profile_3d(patch.x, patch.y, patch.z)

    def _rel_res(case):
        u_p = mesh_interp.interpolate_volume_potential(ptgts, case["traversal"], case["wrangler"], case["potentials"]).get(fp64_queue)
        return float(np.linalg.norm(-patch.laplace(u_p) - k_val**2 * u_p - rho_p) / np.linalg.norm(rho_p))

    t_q2 = _get_helmholtz_3d_tables(shared_table_cache, fp64_queue, 2, k_val, 3)
    t_q3 = _get_helmholtz_3d_tables(shared_table_cache, fp64_queue, 3, k_val, 4)

    res_q2 = _rel_res(_run_3d_case(fp64_queue, t_q2, q_order=2, nlevels=3, fmm_order=14, kernel="helmholtz", wave_number=k_val))
    res_q3_l3 = _rel_res(_run_3d_case(fp64_queue, t_q3[:4], q_order=3, nlevels=3, fmm_order=14, kernel="helmholtz", wave_number=k_val))
    res_q3_l4 = _rel_res(_run_3d_case(fp64_queue, t_q3, q_order=3, nlevels=4, fmm_order=12, kernel="helmholtz", wave_number=k_val))
    assert res_q2 < 4.5 and res_q3_l3 < 0.8 and res_q3_l3 < 0.2 * res_q2
    assert res_q3_l4 < 0.6 * res_q3_l3 and res_q3_l4 < 0.25

    # Multilevel table list matches active single-level table
    c_multi = _run_3d_case(fp64_queue, t_q2[:3], q_order=2, nlevels=2, fmm_order=10, kernel="helmholtz", wave_number=k_val)
    c_single = _run_3d_case(fp64_queue, t_q2[1], q_order=2, nlevels=2, fmm_order=10, kernel="helmholtz", wave_number=k_val)
    p_m, p_s = c_multi["potentials"].get(fp64_queue), c_single["potentials"].get(fp64_queue)
    assert float(np.linalg.norm(p_m - p_s) / np.linalg.norm(p_s)) < 1e-13


@pytest.mark.full_accuracy
def test_volume_fmm_3d_laplace_derivative_invariants(fp64_queue, shared_table_cache):
    from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative, LaplaceKernel
    from sumpy.point_calculus import CalculusPatch

    q_order, nlevels, base = 2, 3, LaplaceKernel(3)
    t_scalar = shared_table_cache(3, "Laplace", q_order, queue=fp64_queue)
    t_dx = shared_table_cache(3, "Laplace-Dx", q_order, nlevels, queue=fp64_queue)
    t_sdx = shared_table_cache(3, "Laplace-SrcDx", q_order, nlevels, queue=fp64_queue)

    # 1) Source vs target derivative antisymmetry (full & far)
    c_tgt = _run_3d_case(fp64_queue, t_dx, q_order=q_order, nlevels=nlevels, fmm_order=10, out_knl=AxisTargetDerivative(0, base), alpha=20.0)
    c_src = _run_3d_case(fp64_queue, t_sdx, q_order=q_order, nlevels=nlevels, fmm_order=10, out_knl=AxisSourceDerivative(0, base), alpha=20.0)
    p_t, p_s = c_tgt["potentials"].get(fp64_queue), c_src["potentials"].get(fp64_queue)
    assert float(np.linalg.norm(p_s + p_t) / max(1.0, float(np.linalg.norm(p_t)))) < 1e-5

    # 2) List 1 odd x-symmetry on constant density
    c_odd = _run_3d_case(fp64_queue, t_dx, q_order=q_order, nlevels=nlevels, fmm_order=10, out_knl=AxisTargetDerivative(0, base), list1_only=True, const_density=True)
    p_odd = c_odd["potentials"].get(fp64_queue)
    pts = c_odd["coords"].T
    idx = {tuple(np.round(p, 12).tolist()): i for i, p in enumerate(pts)}
    odd_errs = [p_odd[i] + p_odd[idx[tuple(np.round([-p[0], p[1], p[2]], 12).tolist())]] for i, p in enumerate(pts)]
    assert float(np.linalg.norm(odd_errs) / max(1.0, float(np.linalg.norm(p_odd)))) < 1e-10

    # 3) Target derivative matches CalculusPatch d/dx sign
    c_u = _run_3d_case(fp64_queue, t_scalar, q_order=q_order, nlevels=nlevels, fmm_order=12, alpha=80.0)
    c_du = _run_3d_case(fp64_queue, t_dx, q_order=q_order, nlevels=nlevels, fmm_order=12, out_knl=AxisTargetDerivative(0, base), alpha=80.0)
    patch = CalculusPatch(center=[0.03, 0.05, 0.07], h=0.12, order=5)
    ptgts = obj_array_1d([cl.array.to_device(fp64_queue, np.ascontiguousarray(c)) for c in (patch.x, patch.y, patch.z)])
    u_p = mesh_interp.interpolate_volume_potential(ptgts, c_u["traversal"], c_u["wrangler"], c_u["potentials"]).get(fp64_queue)
    du_p = mesh_interp.interpolate_volume_potential(ptgts, c_du["traversal"], c_du["wrangler"], c_du["potentials"]).get(fp64_queue)
    fd_dx = patch.dx(u_p)
    rel_match = float(np.linalg.norm(du_p - fd_dx) / max(1.0, float(np.linalg.norm(fd_dx))))
    rel_opp = float(np.linalg.norm(du_p + fd_dx) / max(1.0, float(np.linalg.norm(fd_dx))))
    assert rel_match < 0.5 and rel_match < 0.5 * rel_opp


def test_sumpy_wrangler_no_int32_fft_shape_overflow(
    fp64_queue, shared_table_cache, monkeypatch
):
    """Regression test: int32 box_id_dtype must not overflow Sumpy level starts or Loopy FFT."""
    import pyopencl.tools as cl_tools
    from sumpy.expansion.local import VolumeTaylorLocalExpansion
    from sumpy.expansion.multipole import VolumeTaylorMultipoleExpansion
    from sumpy.fmm import SumpyExpansionWrangler, build_csr_level_starts
    from sumpy.kernel import LaplaceKernel
    from volumential.fmm import (
        FPNDSumpyExpansionWrangler,
        FPNDSumpyTreeIndependentDataForWrangler,
    )
    from volumential.mesh.meshgen import MeshGen2D, build_geometry_info

    q_order = 2
    mesh = MeshGen2D(q_order, 3, a=-1, b=1, queue=fp64_queue)
    _, _, tree, trav = build_geometry_info(
        fp64_queue.context, fp64_queue, 2, q_order, mesh, a=-1, b=1
    )
    assert tree.box_id_dtype == np.dtype(np.int32)

    knl = LaplaceKernel(2)
    tbl = shared_table_cache(2, "Laplace", q_order, queue=fp64_queue)
    tind = FPNDSumpyTreeIndependentDataForWrangler(
        fp64_queue.context,
        lambda order: VolumeTaylorMultipoleExpansion(knl, order),
        lambda order: VolumeTaylorLocalExpansion(knl, order),
        [knl],
        queue=fp64_queue,
    )
    wrangler = FPNDSumpyExpansionWrangler(
        tind,
        fp64_queue,
        trav,
        np.float64,
        lambda *_a: 4,
        {repr(knl): [tbl]},
        q_order,
        pde_conforming=False,
    )

    # 1. tree_level_start_box_nrs promoted to int64 prevents build_csr_level_starts overflow
    lstarts = wrangler.tree_level_start_box_nrs
    assert lstarts.dtype == np.dtype(np.int64)
    big_lstarts = np.array([0, 1, 1_000_001], dtype=np.int64)
    csr = build_csr_level_starts([10, 10], lambda _o: 4096, big_lstarts)
    assert int(csr[-1]) == 4096 * 1_000_001

    # 2. m2l_preproc_mpole_expansion_zeros produces pure Python int shapes
    if tind.m2l_translation.use_preprocessing:
        mpoles = wrangler.multipole_expansion_zeros()
        preproc = wrangler.m2l_preproc_mpole_expansion_zeros(wrangler._actx, mpoles)
        for arr in preproc:
            assert all(type(dim) is int for dim in arr.shape)

    # 3. run_opencl_fft sanitizes np.int32 shapes so > 2 GiB allocations never overflow int32.
    # Keep the real TranslationUnit returned by opencl_fft_app intact (so Sumpy's
    # isinstance(app, lp.TranslationUnit) dispatch works across Sumpy versions) and
    # intercept allocation below Sumpy's dispatch boundary.
    seen_shapes: list[tuple[object, ...]] = []
    seen_sizes: list[int] = []

    raw_fft = tind.opencl_fft_app(
        shape=(10, 4096),
        dtype=np.dtype(np.complex128),
        inverse=False,
    )
    fake_data = cl.array.zeros(fp64_queue, 1, dtype=np.complex128).data
    int32_shaped = cl.array.Array(
        fp64_queue,
        (np.int32(100_000), np.int32(4096)),
        np.dtype(np.complex128),
        data=fake_data,
    )
    assert type(int32_shaped.shape[0]) is np.int32

    orig_base_run_fft = SumpyExpansionWrangler.run_opencl_fft

    def _spy_base_run_fft(self_w, actx, input_vec, *args, **kwargs):
        seen_shapes.append(input_vec.shape)
        return orig_base_run_fft(self_w, actx, input_vec, *args, **kwargs)

    def _stop_alloc(_self, size):
        seen_sizes.append(size)
        raise RuntimeError("stop-before-alloc")

    class _StopAllocator:
        def __call__(self, size):
            seen_sizes.append(size)
            raise RuntimeError("stop-before-alloc")

    monkeypatch.setattr(tind, "opencl_fft_app", lambda *_a, **_kw: raw_fft)
    monkeypatch.setattr(SumpyExpansionWrangler, "run_opencl_fft", _spy_base_run_fft)
    monkeypatch.setattr(cl_tools.DeferredAllocator, "__call__", _stop_alloc)
    if hasattr(wrangler._actx, "allocator"):
        monkeypatch.setattr(wrangler._actx, "allocator", _StopAllocator())

    with pytest.raises(RuntimeError, match="stop-before-alloc"):
        wrangler.run_opencl_fft(
            wrangler._actx,
            int32_shaped,
            inverse=False,
            wait_for=None,
        )

    assert seen_shapes == [(100_000, 4096)]
    assert all(type(d) is int for d in seen_shapes[0])
    assert seen_sizes == [100_000 * 4096 * 16]
    assert type(seen_sizes[0]) is int


# }}}
