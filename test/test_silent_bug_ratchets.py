# SPDX-License-Identifier: MIT
"""Permanent AST ratchets and unit regressions against silent numerical bugs.

Guards the ``volumential/`` tree against three recurring classes of silent
correctness regressions:

1. **ABA-vulnerable ``id(...)`` cache keys**: Python's allocator recycles
   object addresses after garbage collection, so keying a persistent cache by
   ``id(obj)`` without ``weakref`` eviction or content fingerprinting silently
   serves stale entries.
2. **Catastrophic floating-point cancellation**: expanded squared distances
   (``|x|^2 + |y|^2 - 2 x.y``), unguarded ``1 - cos(x)``, ``1 - exp(x)``,
   ``sqrt(a) - sqrt(b)``, and ``log(1 + x)`` lose 6--15 digits under
   translation, sharp corners, or small parameters.
3. **Cache-silenced warnings**: warnings emitted only on cache miss must be
   re-emitted on cache hits so repeat solves do not go silently degraded.
"""

from __future__ import annotations

import ast
import gc
import math
import pathlib
import re
import weakref
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_PKG_ROOT = _REPO_ROOT / "volumential"


# ---------------------------------------------------------------------------
# 1. Permanent AST Ratchet: Ban New ``id(...)`` Cache Keys Repo-Wide
# ---------------------------------------------------------------------------

# Exhaustive audited allowlist of ``(relative_path, enclosing_qualname)`` pairs
# where ``id(...)`` is permitted.  Every entry below is either:
#   - single-call local deduplication / ``nbytes`` memory accounting while all
#     referenced objects remain alive, OR
#   - explicitly ABA-protected via ``weakref.finalize`` / ``weakref.ref`` /
#     strong-reference identity verification in the same routine.
# Removing entries from this set is always allowed; adding any new ``id(...)``
# call anywhere under ``volumential/`` fails CI.
_AUDITED_ID_CALL_SITES: frozenset[tuple[str, str]] = frozenset(
    {
        # ABA-protected weak-tracked cache helpers & identity tokens
        ("_runtime/device.py", "_array_layout_cache_token"),
        ("_runtime/out_of_core/_list1_stream.py", "_queue_cache_token"),
        ("_runtime/out_of_core/_list1_stream.py", "_get_or_build_plan_driver"),
        ("_runtime/out_of_core/_list1_stream.py", "_get_or_build_list1_bundle"),
        ("dmk/ops/_common.py", "_get_sog_transpose_perm_dev"),
        ("dmk/solver/_device_cache.py", "_ctx_dev_bucket"),
        ("fmm/fast_volume_pareto/topology.py", "_get_split_topo"),
        ("fmm/native_driver/_near_lists.py", "_execute_list1_out_of_core_field"),
        (
            "fmm/sumpy/_tree_indep.py",
            "FPNDSumpyTreeIndependentDataForWrangler._for_queue",
        ),
        ("fmm/unified_bbq/_patches.py", "_register_patch_analytic"),
        ("fmm/unified_bbq/_solver.py", "UnifiedBBQSurfaceSolver.__init__"),
        (
            "fmm/unified_boxcode/kernels/_compile_and_launch.py",
            "_launch_compiled_opencl",
        ),
        ("source/_routing.py", "_get_target_routing_impl"),
        # Local single-call nbytes accounting / graph walk / constructor upload
        ("_runtime/aot/dispatch.py", "normalize_isa_targets"),
        (
            "dmk/solver/_solver_shards.py",
            "_DMKSolverShardsBase._estimate_persistent_device_bytes",
        ),
        ("fmm/_array_memory.py", "retained_bytes"),
        ("fmm/_list1_fold_exec.py", "OpenCLRunner.__init__.move"),
        ("fmm/_unequal_lists_exec.py", "_copies_on_device.move"),
        ("fmm/_unequal_lists_exec.py", "OpenCLRunner.__init__"),
        ("fmm/list1_fold.py", "List1FoldPlan.__init__"),
        ("fmm/near_field_manager.py", "_plain_table_bytes"),
        (
            "fmm/taylor_m2l/engine/_far_engine.py",
            "TaylorM2LFarFieldEngine._stored_unequal_lists_bytes",
        ),
        ("fmm/taylor_m2l/operators/_svd.py", "SVDOperators.table_bytes_f64"),
        ("fmm/taylor_m2l/plans/_upload.py", "upload_svd_level_ops"),
        ("fmm/unequal_waves.py", "WaveTables.nbytes"),
        ("fmm/vertex_rcip_hardening/solver.py", "solve_hardened_3d_vertex_rcip"),
        (
            "fmm/vertex_rcip_hardening/two_stage_eval.py",
            "_eval_vertex_downward_fine",
        ),
        ("tables/table/_symmetry.py", "_attach_directional_symmetry_metadata_impl"),
        # Tracked for removal in a separate PR (cutcell_local_fit)
        ("fmm/cutcell_local_fit/surface_bie.py", "_build_self_panel_duffy_matrices"),
        ("fmm/cutcell_local_fit/surface_bie.py", "_build_near_panel_bie_correction"),
    }
)


def _collect_id_call_sites() -> set[tuple[str, str]]:
    """Return every ``(rel_path, enclosing_qualname)`` calling builtin ``id``."""
    found: set[tuple[str, str]] = set()

    class _Visitor(ast.NodeVisitor):
        def __init__(self, rel_path: str) -> None:
            self.rel_path = rel_path
            self.scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_AsyncFunctionDef(
            self, node: ast.AsyncFunctionDef
        ) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Name) and node.func.id == "id":
                qual = ".".join(self.scope) if self.scope else "<module>"
                found.add((self.rel_path, qual))
            self.generic_visit(node)

    for py_path in sorted(_PKG_ROOT.rglob("*.py")):
        rel = py_path.relative_to(_PKG_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")
        if "id(" not in src:
            continue
        tree = ast.parse(src, filename=rel)
        _Visitor(rel).visit(tree)

    return found


def test_no_new_id_cache_keys_repo_wide() -> None:
    """Forbid any unaudited ``id(...)`` call anywhere under ``volumential/``."""
    found = _collect_id_call_sites()
    unexpected = sorted(found - _AUDITED_ID_CALL_SITES)
    assert not unexpected, (
        "New unaudited id(...) call(s) detected in volumential/. Use "
        "weakref.WeakKeyDictionary, weakref.ref identity checks, or "
        "deterministic content fingerprints instead of raw id() cache keys:\n"
        + "\n".join(f"  - {rel}:{qual}" for rel, qual in unexpected)
    )


# ---------------------------------------------------------------------------
# 2. Permanent AST Ratchet: Catastrophic-Cancellation Pattern Scanner
# ---------------------------------------------------------------------------

_CANCELLATION_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        # Guarded by ``small = kr < 1e-2`` Taylor branch before ``np.where``
        ("fmm/recursive_3d_rcip/primitives.py", "exp_minus_1"),
        # Guarded by ``if z < 1e-2:`` Taylor branch (else z >= 1e-2)
        ("fmm/_universal_ts_kernels/_helpers.py", "exp_minus_1"),
        # Integer index log(2 * nu + 1) with nu >= 0 (no small-argument locus)
        ("fmm/exp_m2l/rsr.py", "log_one_plus"),
        # Complex branch-cut Q_0(z) = 0.5*(log(z+1) - log(z-1)) for |z| <= _Q0_FAR
        ("tables/identity/log_channel.py", "log_one_plus"),
        # Tracked separately under cutcell_local_fit
        ("fmm/cutcell_local_fit/basis.py", "one_minus_cos"),
    }
)


def _is_const_number(node: ast.AST, value: float) -> bool:
    """Return True if *node* is an integer/float literal equal to *value*."""
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) == value
    )


def _call_func_name(node: ast.AST) -> str | None:
    """Return trailing function name for ``foo(...)`` or ``mod.foo(...)``."""
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _contains_matmul(node: ast.AST) -> bool:
    """Return True if *node* contains a ``@`` (MatMult) operator."""
    return any(
        isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult)
        for sub in ast.walk(node)
    )


_CANCELLATION_PREFILTER_RE = re.compile(
    r"1(?:\.0)?\s*-\s*(?:[A-Za-z_]\w*\.)?(?:cos|exp)\("
    r"|(?:cos|exp)\([^)]*\)\s*-\s*1(?:\.0)?\b"
    r"|sqrt\([^)]*\)\s*-\s*(?:[A-Za-z_]\w*\.)?sqrt\("
    r"|-\s*2(?:\.0)?\s*\*[^#\n]*@"
    r"|log\(\s*[^#\n]*1(?:\.0)?"
)


def _collect_cancellation_findings() -> list[tuple[str, int, str]]:
    """Scan ``volumential/`` ASTs for classic catastrophic-cancellation idioms."""
    findings: list[tuple[str, int, str]] = []

    for py_path in sorted(_PKG_ROOT.rglob("*.py")):
        rel = py_path.relative_to(_PKG_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")
        if not _CANCELLATION_PREFILTER_RE.search(src):
            continue
        tree = ast.parse(src, filename=rel)

        for node in ast.walk(tree):
            # 1) 1 - cos(x), cos(x) - 1, 1 - exp(x), exp(x) - 1, sqrt(a) - sqrt(b)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                lname = _call_func_name(node.left)
                rname = _call_func_name(node.right)
                if (_is_const_number(node.left, 1.0) and rname == "cos") or (
                    lname == "cos" and _is_const_number(node.right, 1.0)
                ):
                    findings.append((rel, node.lineno, "one_minus_cos"))
                if (_is_const_number(node.left, 1.0) and rname == "exp") or (
                    lname == "exp" and _is_const_number(node.right, 1.0)
                ):
                    findings.append((rel, node.lineno, "exp_minus_1"))
                if lname == "sqrt" and rname == "sqrt":
                    findings.append((rel, node.lineno, "sqrt_diff"))
                # Expanded squared distance: (norm_a + norm_b) - 2.0 * (x @ y)
                if (
                    isinstance(node.left, ast.BinOp)
                    and isinstance(node.left.op, ast.Add)
                    and isinstance(node.right, ast.BinOp)
                    and isinstance(node.right.op, ast.Mult)
                    and (
                        _is_const_number(node.right.left, 2.0)
                        or _is_const_number(node.right.right, 2.0)
                    )
                    and _contains_matmul(node.right)
                ):
                    findings.append((rel, node.lineno, "expanded_gemm_dist_sq"))

            # 2) log(1 + x)
            if (
                _call_func_name(node) == "log"
                and isinstance(node, ast.Call)
                and node.args
            ):
                arg0 = node.args[0]
                if (
                    isinstance(arg0, ast.BinOp)
                    and isinstance(arg0.op, (ast.Add, ast.Sub))
                    and (
                        _is_const_number(arg0.left, 1.0)
                        or (
                            isinstance(arg0.op, ast.Add)
                            and _is_const_number(arg0.right, 1.0)
                        )
                    )
                ):
                    findings.append((rel, node.lineno, "log_one_plus"))

    return findings


def test_no_new_catastrophic_cancellation_patterns() -> None:
    """Forbid unguarded catastrophic-cancellation idioms across ``volumential/``."""
    findings = _collect_cancellation_findings()
    unexpected = [
        (rel, lineno, kind)
        for rel, lineno, kind in findings
        if (rel, kind) not in _CANCELLATION_ALLOWLIST
    ]
    assert not unexpected, (
        "Catastrophic-cancellation pattern(s) detected in volumential/:\n"
        + "\n".join(
            f"  - {rel}:{lineno} ({kind})" for rel, lineno, kind in unexpected
        )
    )


# ---------------------------------------------------------------------------
# 3. Unit Regressions for ABA Cache Fixes, Cancellation Fixes, & Warning Cache
# ---------------------------------------------------------------------------


def test_grouped_orbit_cache_is_content_addressed_across_gc() -> None:
    """Verify ``build_grouped_orbit_metadata`` never returns stale entries on GC."""
    from volumential.tables.list1._orbits import (
        _GROUPED_ORBIT_BASE_CACHE,
        build_grouped_orbit_metadata,
    )

    class _FakeTable:
        dim = 2
        quad_order = 2
        n_q_points = 4
        n_cases = 2
        case_indices = np.array([0, 1], dtype=np.int32)

        def __init__(self, sign_val: int) -> None:
            self._maps = {
                "transform_qpoint_map": np.array(
                    [[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int32
                ),
                "transform_case_map": np.array([[0, 1], [1, 0]], dtype=np.int32),
                "transform_signs": np.array(
                    [[1, 1], [sign_val, sign_val]], dtype=np.int8
                ),
            }

        def _orbit_cache_key(self) -> tuple[Any, ...]:
            return ("fake-orbit-gc-test", 2, 2)

        def _get_orbit_reconstruction_maps(self) -> dict[str, np.ndarray]:
            return self._maps

    _GROUPED_ORBIT_BASE_CACHE.clear()
    signs_seen: list[int] = []
    for sign_val in (1, -1, 1, -1, 1):
        tbl = _FakeTable(sign_val)
        meta = build_grouped_orbit_metadata(tbl, n_tables=1, base=3, shift=1)
        # Case 1 maps to canonical orbit 0 via transform g=1 carrying ``sign_val``.
        signs_seen.append(int(meta.case_sign[1, 0]))
        del tbl
        gc.collect()
    assert signs_seen == [1, -1, 1, -1, 1]


def test_freeze_cache_key_value_uses_content_not_id() -> None:
    """Verify ``_freeze_cache_key_value`` is content-based and GC-invariant."""
    from volumential.source._helpers import _freeze_cache_key_value

    a1 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    a2 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    b = np.array([1.0, 2.0, 4.0], dtype=np.float64)

    k_a1 = _freeze_cache_key_value(a1)
    k_a2 = _freeze_cache_key_value(a2)
    k_b = _freeze_cache_key_value(b)

    assert k_a1 == k_a2
    assert k_a1 != k_b
    assert hash(k_a1) == hash(k_a2)
    # Re-test after GC deletion so address reuse cannot collide
    del a1, a2
    gc.collect()
    a3 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    assert _freeze_cache_key_value(a3) == k_a1
    assert _freeze_cache_key_value(a3) != k_b


def test_coincident_tree_guard_cache_evicts_on_gc() -> None:
    """Verify ``WeakKeyDictionary`` guard cache does not retain dead trees."""
    from volumential.fmm.driver._helpers import (
        _maybe_guard_coincident_source_target_tree,
    )

    class _DummyTree:
        sources_are_targets = False
        nsources = 4
        ntargets = 8

    cache: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()
    for _ in range(5):
        tree = _DummyTree()
        assert not _maybe_guard_coincident_source_target_tree(
            tree, None, cache=cache
        )
        assert len(cache) == 1
        del tree
        gc.collect()
        assert len(cache) == 0


def test_cutcell_volume_point_sources_translation_invariance() -> None:
    """Verify ``_eval_point_sources_chunked`` has zero cancellation at +1e3 shift."""
    from volumential.fmm.cutcell_high_order_bvp.volume import (
        _eval_point_sources_chunked,
    )

    rng = np.random.default_rng(2026)
    src = rng.uniform(-0.5, 0.5, size=(64, 3))
    tgt = src + rng.uniform(-1e-3, 1e-3, size=(64, 3)) + np.array([0.0, 0.0, 1e-2])
    weights = rng.standard_normal(64)

    shift = np.array([1.0e3, -2.0e3, 5.0e2], dtype=np.float64)
    for kern, param in (("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 2.0)):
        u0 = _eval_point_sources_chunked(tgt, src, weights, kern, param)
        u1 = _eval_point_sources_chunked(
            tgt + shift, src + shift, weights, kern, param
        )
        rel = float(np.linalg.norm(u1 - u0) / np.linalg.norm(u0))
        # At shift ~ 2e3 and pair separation ~ 1e-2, coordinate rounding alone is
        # O(eps * 2e3 / 1e-2) ~ 4e-11, whereas expanded |x|^2+|y|^2-2x.y loses
        # O(eps * (2e3)^2 / (1e-2)^2) ~ 1e-5 (6 orders of magnitude worse!).
        assert rel < 1e-10, f"{kern} shifted error {rel:.3e} >= 1e-10"


def test_wedge_opposite_kernel_no_cancellation_at_tiny_angle() -> None:
    """Verify ``_wedge_opposite_kernel`` stays full-precision at tiny angle."""
    from volumential.fmm.corner_power_band.operator import _wedge_opposite_kernel

    om = 1.0e-7
    r = np.array([0.5, 1.0, 2.0], dtype=np.float64)
    val = _wedge_opposite_kernel(r, r, om, "dirichlet")
    # Diagonal entries have rt == rs, so r2 = 4 r^2 sin^2(om/2)
    # => sin(om) / (pi * 4 r sin^2(om/2)) = cos(om/2) / (2 pi r sin(om/2))
    exact_diag = math.cos(0.5 * om) / (2.0 * math.pi * r * math.sin(0.5 * om))
    rel = float(np.max(np.abs(np.diag(val) - exact_diag) / np.abs(exact_diag)))
    assert rel < 1e-14, f"tiny-angle wedge kernel rel err {rel:.3e}"


def test_zonal_distance_no_cancellation_near_sphere() -> None:
    """Verify ``AutomaticZonalExtractor.extract_scalar_zonal_coeffs`` near r == R."""
    from numpy.polynomial.legendre import leggauss, legvander

    from volumential.fmm.universal_target_specific._zonal import (
        AutomaticZonalExtractor,
    )

    r_src = 1.0
    r_tgt = 1.0 - 1.0e-11
    nq = 64
    order = 4
    # Compare against exact cancellation-free meridian quadrature on the same
    # nodes (expanded r^2 + R^2 - 2 r R t loses ~11 digits as t -> 1).
    t_gl, w_gl = leggauss(nq)
    v_leg = legvander(t_gl, order)
    scales = 0.5 * (2.0 * np.arange(order + 1, dtype=np.float64) + 1.0)
    m_leg = (w_gl[:, None] * v_leg) * scales[None, :]
    d_exact = np.sqrt((r_tgt - r_src) ** 2 + 2.0 * r_tgt * r_src * (1.0 - t_gl))
    ref = (1.0 / d_exact) @ m_leg

    coeffs = AutomaticZonalExtractor.extract_scalar_zonal_coeffs(
        lambda d: 1.0 / np.maximum(d, 1e-300),
        r_tgt,
        r_src,
        order=order,
        n_quad=nq,
    )
    assert np.all(np.isfinite(coeffs))
    assert float(np.max(np.abs(coeffs - ref) / np.abs(ref))) < 1e-14


def test_prolate_spheroid_tiny_tilt_orthogonal() -> None:
    """Verify Rodrigues rotation stays orthogonal to machine epsilon at tiny tilt."""
    from volumential.fmm.octree_bie_multigrid.meshes import (
        make_prolate_spheroid_tri_mesh,
    )

    m0 = make_prolate_spheroid_tri_mesh(
        aspect_ratio=3.0, n_z=12, n_theta=12, quad_order=2, tilt_deg=0.0
    )
    m1 = make_prolate_spheroid_tri_mesh(
        aspect_ratio=3.0, n_z=12, n_theta=12, quad_order=2, tilt_deg=1e-7
    )
    assert np.all(np.isfinite(m1.nodes))
    # Total surface area is rotation-invariant to machine precision
    area0 = float(np.sum(m0.quad_weights))
    area1 = float(np.sum(m1.quad_weights))
    assert abs(area1 - area0) / area0 < 1e-14


def test_source_table_cache_reemits_warnings_on_cache_hit() -> None:
    """Verify cached table hits re-emit warnings instead of silencing them."""
    from volumential.source._evaluation import _get_table_for_kernel_impl

    fake_knl = SimpleNamespace(
        __repr__=lambda self: "FakeHelmholtzKernel(dim=3)",
    )
    cache_key = (repr(fake_knl), ())
    fake_table = object()
    fake_self = SimpleNamespace(
        _near_field_table=None,
        ambient_dim=3,
        _table_cache={cache_key: fake_table},
        _table_cache_warnings={
            cache_key: [("windowed order exceeded", RuntimeWarning)]
        },
    )

    # Patch _classify_sumpy_kernel to avoid importing sumpy in this pure-CPU check
    import volumential.source._evaluation as eval_mod

    orig_classify = eval_mod._classify_sumpy_kernel
    eval_mod._classify_sumpy_kernel = lambda _k: ("Helmholtz", 3, None)
    try:
        for _ in range(2):
            with pytest.warns(RuntimeWarning, match="windowed order exceeded"):
                tbl = _get_table_for_kernel_impl(fake_self, fake_knl, {}, None)  # type: ignore[arg-type]
            assert tbl is fake_table
    finally:
        eval_mod._classify_sumpy_kernel = orig_classify
