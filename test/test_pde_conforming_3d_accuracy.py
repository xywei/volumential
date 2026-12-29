# SPDX-License-Identifier: MIT
"""3D accuracy of the PDE-conforming near field against plain List 1 tables.

The yardstick is the assembled potential of a smooth density at the leaves'
Gauss--Legendre nodes, compared with the exact potential and with the same FMM
run on the plain (uncompressed) List 1 tables. Single-pair List 1 fields are
singular at the source box's faces, so they are not a useful yardstick; the
assembled field is (see ``doc/source/design-notes/pde-conforming-fmm.md``).
"""

from __future__ import annotations

import gc
import warnings

import numpy as np
import pytest

import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sk

from volumential.fmm import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    PDEConformingConfig,
)
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm.pde_conforming import select_chebyshev_mode_indices
from volumential.fmm.pde_conforming.basis import (
    _build_1d_gl_to_cheb,
    _build_equilibrated_projector,
    _build_equilibrated_projector_with_orthonormal,
    _build_octant_butterfly_meta,
    _build_particular_solver_derivatives,
    _default_harm_deg,
    _eval_conforming_taylor_basis_numpy,
    _fold_modal_to_octant_matrix,
    _mode_parity,
    _strip_muted_bubbles_basis,
    _whole_density_particular_operator,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info
from volumential.tables.table import DuffyBuildConfig


_CENTER = np.array([0.03, -0.02, 0.01])


def _density(name: str, pts: np.ndarray, sigma: float = 0.0):
    """Return ``(f, u)`` with ``(-Laplace + sigma) u = f`` at points (3, n).

    ``"bump"`` is the compactly supported ``(1 - r^2/R^2)^8`` with ``R = 0.45``
    (exact, no truncation by the root box); ``"gauss"`` is ``exp(-150 r^2)``,
    whose mass outside the unit root box is below ``1e-12``.
    """
    rho = pts - _CENTER[:, None]
    r2 = np.sum(rho * rho, axis=0)
    if name == "gauss":
        a = 150.0
        u = np.exp(-a * r2)
        f = (6.0 * a - 4.0 * a * a * r2) * u
    elif name == "bump":
        big_r2, m = 0.45**2, 8
        s = r2 / big_r2
        om = np.where(s < 1.0, 1.0 - s, 0.0)
        u = om**m
        lap = (4 * m * (m - 1) * om ** (m - 2) * s - 6 * m * om ** (m - 1)) / big_r2
        f = -np.where(s < 1.0, lap, 0.0)
    else:
        raise ValueError(name)
    return f + sigma * u, u


def _tree_indep(ctx, knl):
    return FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                knl, o, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                knl, o, use_rscale=use_rscale
            )
        ),
        target_kernels=[knl],
    )


def _node_errors_vs_plain(
    queue,
    get_table,
    *,
    q: int,
    nlevels: int,
    kernel: str = "laplace",
    param: float = 0.0,
    p_fmm: int = 12,
    build_config: DuffyBuildConfig | None = None,
    densities: tuple[str, ...] = ("bump", "gauss"),
    pde_config: PDEConformingConfig | None = None,
    potentials: dict | None = None,
):
    """Return ``{density: (err_plain, err_pde)}`` and the PDE-conforming wrangler.

    Errors are the maximum over the nodes of ``|u_h - u|`` over ``max |u|``.
    The second wrangler is built with *pde_config*, or with the default
    ``pde_conforming="auto"`` when it is ``None``. If *potentials* is a dict,
    it receives ``{density: (u_plain, u_pde)}``.
    """
    ctx = queue.context
    a, b = -0.5, 0.5
    mesh = MeshGen3D(q, nlevels, a=a, b=b, queue=queue)
    q_pts, q_w, _tree, trav = build_geometry_info(ctx, queue, 3, q, mesh, a=a, b=b)
    pts = np.stack([q_pts[d].get(queue) for d in range(3)], axis=0)
    w = q_w.get(queue)
    leaf_lv = nlevels - 1

    if kernel == "laplace":
        knl, kkw, sigma, dtype = sk.LaplaceKernel(3), None, 0.0, np.float64
    elif kernel == "helmholtz":
        knl, kkw, sigma, dtype = (
            sk.HelmholtzKernel(3), {"k": param}, -(param**2), np.complex128
        )
    else:
        raise ValueError(kernel)

    cfg = build_config
    if kernel == "laplace":
        tbl_kw = {} if cfg is None else {"build_config": cfg}
        tbl = get_table(3, "Laplace", q, queue=queue, **tbl_kw)
    else:
        tbl_kw = {} if cfg is None else {"build_config": cfg}
        tbl = get_table(
            3, "Helmholtz", q, source_box_level=leaf_lv, dtype=dtype,
            queue=queue, sumpy_knl=knl, k=param, **tbl_kw,
        )

    ti = _tree_indep(ctx, knl)
    l2o = lambda k, o, t, lev: p_fmm  # noqa: E731
    common: dict = {}
    if kkw is not None:
        common["kernel_extra_kwargs"] = kkw
    if kernel == "laplace":
        common["list1_extra_kwargs"] = {"infer_kernel_scaling": True}
    w_plain = FPNDSumpyExpansionWrangler(
        ti, queue, trav, dtype, l2o, tbl, q, pde_conforming=False, **common
    )
    w_pde = FPNDSumpyExpansionWrangler(
        ti, queue, trav, dtype, l2o, tbl, q,
        pde_conforming="auto" if pde_config is None else pde_config,
        **common,
    )
    out = {}
    for name in densities:
        f, u = _density(name, pts, sigma=sigma)
        f_dev = cla.to_device(queue, f.astype(dtype))
        sw_dev = cla.to_device(queue, (f * w).astype(dtype))
        scale = float(np.max(np.abs(u)))
        u_plain = drive_volume_fmm(trav, w_plain, sw_dev, f_dev)[0].get(queue)
        u_pde = drive_volume_fmm(trav, w_pde, sw_dev, f_dev)[0].get(queue)
        if potentials is not None:
            potentials[name] = (u_plain, u_pde)
        out[name] = (
            float(np.max(np.abs(u_plain - u))) / scale,
            float(np.max(np.abs(u_pde - u))) / scale,
        )
    return out, w_pde


def _assert_matches_plain(errs, w_pde, *, ratio: float, label: str):
    eng = w_pde._pde_conforming_engine
    assert eng is not None and w_pde._pde_conforming_active(), label
    for name, (e_plain, e_pde) in errs.items():
        assert e_pde <= ratio * e_plain, (
            f"{label} {name}: PDE-conforming node error {e_pde:.3e} exceeds "
            f"{ratio} x plain-table error {e_plain:.3e} (harm_deg={eng.harm_deg})"
        )


# ---------------------------------------------------------------------------
# Unit checks: degree rule, rank-revealing node projector, stripping pivots
# ---------------------------------------------------------------------------


def test_3d_second_order_default_degree_rule():
    """3D second-order PDEs take p = min(3q - 5, 28) (q >= 3); 2D defaults unchanged.

    At ``q = 3`` the rule gives ``p = 4``, the largest degree the 27 nodes
    accept; it is plain-table accurate only from ``q = 4`` on, so ``"auto"``
    runs the plain tables at ``q = 3`` in 3D (see
    ``test_3d_q3_auto_resolves_to_plain_tables``). Above degree 28, 3D harmonic
    Taylor polynomials lose binary64 projector conditioning, so ``q >= 12``
    caps cleanly at ``p = 28``.
    """
    for q in range(3, 17):
        expected = min(3 * q - 5, 28)
        assert _default_harm_deg(3, q, 2) == expected
        # The rule's target space never exceeds the q^3 nodes.
        assert (expected + 1) ** 2 <= q**3
    assert _default_harm_deg(3, 2, 2) == 1
    degs_2d = [_default_harm_deg(2, q, 2) for q in (2, 3, 4, 5, 6, 8)]
    assert degs_2d == [1, 3, 5, 7, 11, 15]


class _StubEngine:
    """Engine stand-in that accepts every wrangler."""

    def __init__(self, wrangler, config):
        self.config = config

    @staticmethod
    def check_compatibility(wrangler):
        return True, ""


def _resolve_pde_conforming(dim: int, q: int, value, list1_backend: str = "auto"):
    """Run the wranglers' shared ``pde_conforming`` resolution on a stub."""
    from types import SimpleNamespace

    from volumential.fmm._base import _FPNDWranglerBase

    stub = SimpleNamespace(
        quad_order=q,
        tree=SimpleNamespace(dimensions=dim),
        list1_extra_kwargs={"list1_backend": list1_backend},
    )
    _FPNDWranglerBase._init_pde_conforming(
        stub, value, _StubEngine, backend_label="stub"
    )
    return stub


def test_auto_pde_conforming_resolution_by_dimension_and_order():
    """``"auto"`` compresses from ``q = 3`` in 2D and from ``q = 4`` in 3D.

    At ``q = 3`` in 3D the compressed near field is 1.0 to 1.9 times less
    accurate at the nodes than the plain tables, so the default runs the plain
    tables there; an explicit ``True`` or config still selects the compressed
    route.
    """
    for dim, q, active in [
        (2, 2, False), (2, 3, True), (2, 4, True), (2, 6, True),
        (3, 2, False), (3, 3, False), (3, 4, True), (3, 6, True), (3, 10, True),
    ]:
        stub = _resolve_pde_conforming(dim, q, "auto")
        assert stub._pde_conforming_auto
        assert (stub.pde_conforming is not None) == active, (dim, q)
        assert (stub._pde_conforming_engine is not None) == active, (dim, q)
    for value in (True, PDEConformingConfig(), {"strip_muted": True}):
        stub = _resolve_pde_conforming(3, 3, value)
        assert not stub._pde_conforming_auto
        assert isinstance(stub._pde_conforming_engine, _StubEngine)
        assert stub._pde_conforming_engine.config == stub.pde_conforming
    assert _resolve_pde_conforming(3, 4, "auto", "loopy").pde_conforming is None
    assert _resolve_pde_conforming(3, 3, False)._pde_conforming_engine is None


def test_node_projector_is_rank_revealing():
    """A target basis that is rank-deficient on the grid, or has a column vanishing
    at every node, still yields the weighted orthogonal projection onto its range."""
    rng = np.random.default_rng(7)
    n_q, r = 64, 40
    w = rng.uniform(0.5, 1.5, n_q)
    base = rng.standard_normal((n_q, r))
    mix = rng.standard_normal((r, 15))
    # The last column vanishes at every node, as a grid-null mode can.
    vmat = np.column_stack([base, base @ mix, np.zeros(n_q)])
    pmat = _build_equilibrated_projector(vmat, w, 7, 4, 3)
    assert pmat.shape == (vmat.shape[1], n_q)
    sw = np.sqrt(w)
    proj = vmat @ pmat
    # Reproduces its range ...
    assert np.max(np.abs(proj @ base - base)) < 1e-11 * np.max(np.abs(base))
    # ... and is the W-orthogonal projection (symmetric in the W inner product).
    sym = (sw[:, None] * proj) / sw[None, :]
    assert np.max(np.abs(sym - sym.T)) < 1e-11
    assert np.max(np.abs(proj @ proj - proj)) < 1e-11


def _grid_reflections(q: int) -> list[np.ndarray]:
    """Node permutations of the three axis reflections of the q^3 tensor grid."""
    idx = np.arange(q**3).reshape(q, q, q)
    return [np.flip(idx, axis=a).ravel() for a in range(3)]


def test_node_projector_commutes_with_grid_reflections():
    """With column parities every row of ``P_H`` is exactly even or odd under
    each grid reflection, like its column, even when the basis has near-null
    directions in several parity sectors.

    A single truncated SVD mixes the sectors through those directions, so its
    rows carry cross-parity parts of about ``eps / s_min``, and on multi-level
    trees the local expansion's remainder outside H_p then failed its 2^3-way
    parity fold.
    """
    q = 5
    t, w1 = np.polynomial.legendre.leggauss(q)
    xi, w1 = 0.5 * t, 0.5 * w1
    grids = np.meshgrid(xi, xi, xi, indexing="ij")
    x, y, z = (g.ravel() for g in grids)
    w = np.einsum("i,j,k->ijk", w1, w1, w1).ravel()
    exps = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
    cols = [x**a * y**b * z**c for a, b, c in exps]
    pars = [(a & 1) | ((b & 1) << 1) | ((c & 1) << 2) for a, b, c in exps]
    # Near-null directions of similar sizes in four parity sectors: a column
    # plus a small multiple of a same-parity degree-4 factor outside the span.
    xs, ys, zs = x / xi[-1], y / xi[-1], z / xi[-1]
    near = [
        ((0, 0, 0), xs**4, 3e-6),
        ((1, 0, 0), ys**4, 5e-6),
        ((0, 1, 1), xs**4, 4e-6),
        ((1, 1, 0), zs**4, 6e-6),
    ]
    for (a, b, c), bump, eps in near:
        base = x**a * y**b * z**c
        cols.append(base + eps * base * bump)
        pars.append((a & 1) | ((b & 1) << 1) | ((c & 1) << 2))
    vmat = np.column_stack(cols)
    pmat = _build_equilibrated_projector(vmat, w, 7, q, 3, col_parities=pars)
    # Each row of P_H only sees nodal data of its own column's parity.
    for i, par in enumerate(pars):
        for a, perm in enumerate(_grid_reflections(q)):
            sgn = -1.0 if (par >> a) & 1 else 1.0
            assert np.array_equal(pmat[i, perm], sgn * pmat[i])
    # Still the projection onto the range.
    proj = vmat @ pmat
    assert np.max(np.abs(proj @ vmat - vmat)) < 1e-8 * np.max(np.abs(vmat))


@pytest.mark.parametrize(
    ("q", "sigma_hat"), [(10, 0.0), (12, 0.0), (8, 6.25), (8, -6.25)]
)
def test_muted_bubble_stripping_is_well_conditioned(q: int, sigma_hat: float):
    """The oblique active/muted split holds to roundoff with bounded operators.

    Greedy highest-degree pivoting made ``P_act`` grow like ``1e8`` at ``q = 10``
    (Laplace) and ``1e10`` at ``q = 8`` with ``|sigma_hat| = 6.25``, which failed
    the absolute identity check; degree-priority pivoting keeps it near 4.
    """
    xi, _, _, _ = _build_1d_gl_to_cheb(q)
    grids = np.meshgrid(xi, xi, xi, indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=0)
    modes = select_chebyshev_mode_indices(3, q, "max")
    p_act, r_act, p_mut, u_mut = _strip_muted_bubbles_basis(
        3, modes, pts, sigma_hat=sigma_hat
    )
    n_src = len(modes)
    n_mut = (q - 4) ** 3
    assert p_mut.shape[0] == n_mut
    assert r_act.shape == (n_src, n_src - n_mut)
    assert u_mut[(0, 0, 0)].shape == (q**3, n_mut)
    # P_act is the conditioning that matters: every off-self List 1 case and
    # the far field act on p_act @ src_raw.
    assert np.max(np.sum(np.abs(p_act), axis=1)) < 20.0
    # The muted projector I - R_act P_act is a projection to roundoff.
    q_mut = np.eye(n_src) - r_act @ p_act
    assert np.max(np.abs(q_mut @ q_mut - q_mut)) < 1e-10
    # Low-degree polynomials carry no muted amplitude.
    for i, m in enumerate(modes):
        if sum(m) < 4:
            assert np.max(np.abs(p_mut[:, i])) == 0.0


def test_muted_bubble_stripping_rejects_ill_conditioned_pivots(monkeypatch):
    """The identity check is absolute and ``P_act`` is bounded, so pivots that
    leave the split ill-conditioned are refused rather than used.

    The earlier greedy highest-degree pivots give ``||P_act||`` near ``1e8``
    and an identity residual near ``1e-8`` at ``q = 10``.
    """
    import volumential.fmm.pde_conforming.basis as pde_basis

    def greedy(m_norm, order, k, tau=0.5):
        # The pivoting used before degree priority: take every candidate, in
        # degree order, whose deflated row is not negligible.
        piv, basis = [], []
        for r in order:
            row = np.array(m_norm[r], dtype=np.float64)
            for v in basis:
                row -= np.vdot(v, row) * v
            nrm = float(np.linalg.norm(row))
            if nrm > 1e-6:
                basis.append(row / nrm)
                piv.append(r)
                if len(piv) == k:
                    break
        return piv

    monkeypatch.setattr(pde_basis, "_degree_priority_pivots", greedy)
    # The decomposition is memoized: a test that built this basis earlier in
    # the same process would otherwise hand back its result, and the patched
    # pivots would never run.
    pde_basis._strip_muted_bubbles_basis_cached.cache_clear()
    q = 10
    xi, _, _, _ = _build_1d_gl_to_cheb(q)
    grids = np.meshgrid(xi, xi, xi, indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=0)
    modes = select_chebyshev_mode_indices(3, q, "max")
    with pytest.raises(RuntimeError, match="muted-bubble"):
        _strip_muted_bubbles_basis(3, modes, pts)


# ---------------------------------------------------------------------------
# End to end: assembled node error against plain tables and exact potentials
# ---------------------------------------------------------------------------


def test_3d_q3_auto_resolves_to_plain_tables(fp64_queue, shared_table_cache):
    """q = 3 in 3D: the default ``"auto"`` runs the plain tables, bit for bit.

    The compressed near field cannot reach plain-table accuracy at ``q = 3``
    (see ``test_3d_laplace_q3_explicit_compressed_stays_within_twice_plain``),
    so the default never selects it there.
    """
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=6, radial_quad_order=12
    )
    pots: dict = {}
    _, w_auto = _node_errors_vs_plain(
        fp64_queue, shared_table_cache, q=3, nlevels=2, p_fmm=10,
        build_config=cfg, densities=("bump",), potentials=pots,
    )
    assert w_auto._pde_conforming_auto
    assert w_auto.pde_conforming is None
    assert w_auto._pde_conforming_engine is None
    assert not w_auto._pde_conforming_active()
    (u_plain, u_auto), = pots.values()
    assert np.array_equal(u_auto, u_plain)


def test_3d_laplace_q3_explicit_compressed_stays_within_twice_plain(
    fp64_queue, shared_table_cache
):
    """q = 3 on 512 leaves, compressed route requested explicitly: p = 4 stays
    within twice the plain tables.

    ``p = 4`` is the largest degree the 27 nodes accept (``H_5`` has 36 modes),
    so ``q = 3`` cannot reach plain-table accuracy; on larger test sets its
    node error is 1.0 to 1.9 times the plain tables'. The earlier default
    ``p = 3`` lost up to a factor of 39. ``"auto"`` runs the plain tables here.
    """
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=6, radial_quad_order=12
    )
    errs, w_pde = _node_errors_vs_plain(
        fp64_queue, shared_table_cache, q=3, nlevels=4, p_fmm=10, build_config=cfg,
        pde_config=PDEConformingConfig(),
    )
    _assert_matches_plain(errs, w_pde, ratio=2.0, label="q=3 L=4")
    assert w_pde._pde_conforming_engine.harm_deg == 4


def test_3d_laplace_q6_matches_plain_tables(fp64_queue, shared_table_cache):
    """q = 6 on 8 leaves: the default near field is as accurate as plain tables.

    With the earlier default degree ``q + 1`` this case lost a factor of 25 to
    200 against plain tables at the nodes.
    """
    errs, w_pde = _node_errors_vs_plain(
        fp64_queue, shared_table_cache, q=6, nlevels=2, p_fmm=10, build_config=None
    )
    _assert_matches_plain(errs, w_pde, ratio=1.3, label="q=6 L=2")
    assert w_pde._pde_conforming_engine.harm_deg == 13
    gc.collect()


def _strip_and_no_strip(
    queue, get_table, *, q: int, nlevels: int, adaptive: bool = False
):
    """Return ``(trav, pts, w, {strip: wrangler})`` for 3D Laplace."""
    mesh = MeshGen3D(q, nlevels, a=-0.5, b=0.5, queue=queue)
    if adaptive:
        dist = np.linalg.norm(mesh.get_cell_centers() - 0.2, axis=1)
        mesh.update_mesh(
            -dist, top_fraction_of_cells=0.05, bottom_fraction_of_cells=0.0
        )
    q_pts, q_w, tree, trav = build_geometry_info(
        queue.context, queue, 3, q, mesh, a=-0.5, b=0.5
    )
    assert (tree.nlevels > nlevels) == adaptive
    pts = np.stack([ax.get(queue) for ax in q_pts], axis=0)
    knl = sk.LaplaceKernel(3)
    table = get_table(3, "Laplace", q, queue=queue)
    ti = _tree_indep(queue.context, knl)
    wranglers = {}
    for strip in (True, False):
        wranglers[strip] = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.float64, lambda *_: 6, table, q,
            list1_extra_kwargs={"infer_kernel_scaling": True},
            pde_conforming=PDEConformingConfig(strip_muted=strip),
        )
        assert wranglers[strip]._pde_conforming_active()
        engine = wranglers[strip]._pde_conforming_engine
        assert (engine.n_src < q**3) == strip
    return trav, pts, q_w.get(queue), wranglers


def _near_field(queue, trav, wrangler, f, w):
    """Return the List 1 part of the potential of the nodal density *f*."""
    return drive_volume_fmm(
        trav, wrangler, cla.to_device(queue, f * w), cla.to_device(queue, f),
        list1_only=True,
    )[0].get(queue)


@pytest.mark.parametrize(
    ("q", "nlevels", "adaptive", "tol"),
    [(6, 3, False, 1e-12), (6, 3, True, 1e-12), (10, 2, False, 1e-11)],
)
def test_3d_muted_stripping_does_not_change_the_potential(
    fp64_queue, shared_table_cache, q, nlevels, adaptive, tol
):
    """Muted stripping only saves work: the node values match without it.

    A plane wave has content in every tensor mode. With the particular solution
    of the active part alone the two runs differed by more than 1e-6 in all
    three cases. The ``q = 10`` case also covers the set-up on a uniform tree,
    where promoting the ill-conditioned target basis to its parity-blocked
    :math:`L^2(w)`-orthonormal pair removes the ``~1e-8`` stored-table rounding
    floor and keeps the own-box parity fold and strip/no-strip agreement near
    machine precision.
    """
    queue = fp64_queue
    trav, pts, w, wranglers = _strip_and_no_strip(
        queue, shared_table_cache, q=q, nlevels=nlevels, adaptive=adaptive
    )
    f = np.cos(16.0 * (np.array([0.48, 0.6, 0.64]) @ pts) + 0.3)
    u = {
        strip: _near_field(queue, trav, wrangler, f, w)
        for strip, wrangler in wranglers.items()
    }
    diff = np.max(np.abs(u[True] - u[False])) / np.max(np.abs(u[False]))
    assert diff < tol, f"{diff:.2e}"
    del wranglers, u
    gc.collect()


def test_3d_muted_bubble_density_error_is_bounded(fp64_queue, shared_table_cache):
    """A density made only of muted bubbles carries the projection error.

    It was exact when the particular solution was taken of the active part
    alone. A bubble ``-Laplace(Phi^2 w)`` with constant ``w`` still is, because
    its particular solution leaves a remainder of low degree. With random
    coefficients in every box the error is about 4e-4 of the potential of a
    random full-degree density of the same size, whose own error is 100 times
    as large.
    """
    q = 6
    queue = fp64_queue
    trav, pts, w, wranglers = _strip_and_no_strip(
        queue, shared_table_cache, q=q, nlevels=2
    )
    n_boxes = pts.shape[1] // q**3
    blocks = pts.reshape(3, n_boxes, q**3)
    h = 0.5
    t = (blocks - blocks.mean(axis=2, keepdims=True)) / (h / 2)
    cheb = np.polynomial.chebyshev

    def bubble(coeffs):
        """Return ``(f, u)``, ``u = h^2 Phi^2 w``, for *coeffs* of ``w`` per box."""
        phi2 = cheb.poly2cheb([1.0, 0.0, -2.0, 0.0, 1.0])
        value, second = [], []
        for ax in range(3):
            cols = [cheb.chebmul(phi2, np.eye(q - 4)[k]) for k in range(q - 4)]
            value.append(np.stack([cheb.chebval(t[ax], c) for c in cols], axis=-1))
            diffs = [4.0 * cheb.chebder(c, 2) for c in cols]
            second.append(np.stack([cheb.chebval(t[ax], c) for c in diffs], axis=-1))

        def tensor(factors):
            return np.einsum("bni,bnj,bnk,bijk->bn", *factors, coeffs).ravel()

        f = -sum(
            tensor([second[a] if a == ax else value[a] for a in range(3)])
            for ax in range(3)
        )
        scale = np.max(np.abs(f))
        return f / scale, h * h * tensor(value) / scale

    rng = np.random.default_rng(3)
    rough = rng.standard_normal((n_boxes,) + (q - 4,) * 3)
    smooth = np.zeros_like(rough)
    smooth[:, 0, 0, 0] = 1.0
    general = np.einsum(
        "bni,bnj,bnk,bijk->bn",
        *[cheb.chebvander(t[ax], q - 1) for ax in range(3)],
        rng.standard_normal((n_boxes,) + (q,) * 3),
    ).ravel()
    general /= np.max(np.abs(general))
    size = np.max(np.abs(_near_field(queue, trav, wranglers[False], general, w)))
    err_rough, err_smooth = (
        np.max(np.abs(_near_field(queue, trav, wranglers[True], f, w) - u))
        for f, u in (bubble(rough), bubble(smooth))
    )
    assert err_rough < 2e-3 * size
    assert err_smooth < 1e-11 * size


@pytest.fixture(scope="module")
def _q4_l2_plain_context(fp64_queue, shared_table_cache):
    """Shared q=4 L=2 Laplace mesh, table, and plain-table reference solve."""
    ctx = fp64_queue.context
    a, b = -0.5, 0.5
    mesh = MeshGen3D(4, 2, a=a, b=b, queue=fp64_queue)
    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, fp64_queue, 3, 4, mesh, a=a, b=b
    )
    pts = np.stack([q_pts[d].get(fp64_queue) for d in range(3)], axis=0)
    w = q_w.get(fp64_queue)
    knl = sk.LaplaceKernel(3)
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=6, radial_quad_order=12
    )
    tbl = shared_table_cache(3, "Laplace", 4, queue=fp64_queue, build_config=cfg)
    ti = _tree_indep(ctx, knl)
    l2o = lambda k, o, t, lev: 8  # noqa: E731
    w_plain = FPNDSumpyExpansionWrangler(
        ti, fp64_queue, trav, np.float64, l2o, tbl, 4,
        pde_conforming=False,
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    f, u = _density("bump", pts, sigma=0.0)
    f_dev = cla.to_device(fp64_queue, f.astype(np.float64))
    sw_dev = cla.to_device(fp64_queue, (f * w).astype(np.float64))
    scale = float(np.max(np.abs(u)))
    u_plain = drive_volume_fmm(trav, w_plain, sw_dev, f_dev)[0].get(fp64_queue)
    e_plain = float(np.max(np.abs(u_plain - u))) / scale
    return {
        "trav": trav,
        "tbl": tbl,
        "ti": ti,
        "l2o": l2o,
        "u": u,
        "scale": scale,
        "f_dev": f_dev,
        "sw_dev": sw_dev,
        "e_plain": e_plain,
    }


def test_3d_explicit_low_degree_warns_and_default_does_not(
    fp64_queue, _q4_l2_plain_context
):
    """A user-chosen degree below the 3D rule is honoured, but not silently."""
    c = _q4_l2_plain_context
    with pytest.warns(UserWarning, match="harm_deg=5 is below"):
        w_low = FPNDSumpyExpansionWrangler(
            c["ti"], fp64_queue, c["trav"], np.float64, c["l2o"], c["tbl"], 4,
            pde_conforming=PDEConformingConfig(harm_deg=5),
            list1_extra_kwargs={"infer_kernel_scaling": True},
        )
        drive_volume_fmm(c["trav"], w_low, c["sw_dev"], c["f_dev"])
    assert w_low._pde_conforming_engine.harm_deg == 5
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w_pde = FPNDSumpyExpansionWrangler(
            c["ti"], fp64_queue, c["trav"], np.float64, c["l2o"], c["tbl"], 4,
            pde_conforming="auto",
            list1_extra_kwargs={"infer_kernel_scaling": True},
        )
        u_pde = drive_volume_fmm(c["trav"], w_pde, c["sw_dev"], c["f_dev"])[0].get(
            fp64_queue
        )
    assert not [w_msg for w_msg in caught if "is below" in str(w_msg.message)]
    assert w_pde._pde_conforming_engine.harm_deg == 7
    e_pde = float(np.max(np.abs(u_pde - c["u"]))) / c["scale"]
    _assert_matches_plain(
        {"bump": (c["e_plain"], e_pde)}, w_pde, ratio=1.3, label="q=4 L=2"
    )


def test_3d_unstable_node_projector_falls_back_to_plain(
    fp64_queue, _q4_l2_plain_context, monkeypatch
):
    """When the computed node-projector bound is exceeded the wrangler runs the
    plain table path, with the reason recorded, instead of losing accuracy."""
    import volumential.fmm.pde_conforming.engine as pde_engine

    monkeypatch.setattr(pde_engine, "_MAX_NODE_LEBESGUE", 1.0)
    c = _q4_l2_plain_context
    w_pde = FPNDSumpyExpansionWrangler(
        c["ti"], fp64_queue, c["trav"], np.float64, c["l2o"], c["tbl"], 4,
        pde_conforming="auto",
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    u_pde = drive_volume_fmm(c["trav"], w_pde, c["sw_dev"], c["f_dev"])[0].get(
        fp64_queue
    )
    eng = w_pde._pde_conforming_engine
    assert eng is not None and not w_pde._pde_conforming_active()
    assert "Lebesgue" in eng.fallback_reason
    e_pde = float(np.max(np.abs(u_pde - c["u"]))) / c["scale"]
    assert abs(e_pde - c["e_plain"]) <= 1e-12 * max(c["e_plain"], 1.0)


@pytest.mark.full_accuracy
@pytest.mark.parametrize(("q", "nlevels"), [(8, 2), (8, 3), (10, 2)])
def test_3d_laplace_high_order_matches_plain_tables(
    fp64_queue, shared_table_cache, q, nlevels
):
    """q = 8 and 10 with the default table build: node errors match plain tables.

    The earlier default lost a factor of 80 to 6,000 at ``q = 8`` and refused
    ``q = 10``.
    """
    errs, w_pde = _node_errors_vs_plain(
        fp64_queue, shared_table_cache, q=q, nlevels=nlevels, p_fmm=16
    )
    _assert_matches_plain(errs, w_pde, ratio=1.3, label=f"q={q} L={nlevels}")
    assert w_pde._pde_conforming_engine.harm_deg == 3 * q - 5


@pytest.mark.full_accuracy
def test_3d_helmholtz_q8_matches_plain_tables(fp64_queue, shared_table_cache):
    """Helmholtz at q = 8 with muted stripping on (single level, sigma != 0).

    The earlier default refused this case: the stripping pivots were too badly
    conditioned for the identity check. At ``p = 19`` the target basis is
    rank-deficient on the nodes, and the local-expansion remainder must still
    pass its parity fold at the default tolerance.
    """
    errs, w_pde = _node_errors_vs_plain(
        fp64_queue, shared_table_cache, q=8, nlevels=2, kernel="helmholtz",
        param=8.0, p_fmm=16,
    )
    _assert_matches_plain(errs, w_pde, ratio=1.3, label="helmholtz q=8 L=2")
    eng = w_pde._pde_conforming_engine
    assert eng.harm_deg == 19 and eng.n_src < 8**3


# ---------------------------------------------------------------------------
# Whole-density particular solution & orthonormal target projector regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q", "kernel_kind", "param", "deriv_alpha"),
    [
        (6, "laplace", 0.0, (0, 0, 0)),
        (8, "laplace", 0.0, (0, 0, 0)),
        (10, "laplace", 0.0, (0, 0, 0)),
        (8, "laplace", 0.0, (1, 0, 0)),
        (8, "yukawa", 2.5, (0, 0, 0)),
        (8, "helmholtz", 2.5, (0, 0, 0)),
    ],
)
def test_whole_density_particular_operator_parity_and_exactness(
    fp64_queue, q: int, kernel_kind: str, param: float, deriv_alpha: tuple[int, ...]
):
    """Whole-density ``S_raw`` built with ``(Q_orth, P_orth)`` passes octant
    parity folding to near machine precision (including uniform ``q = 10``,
    where raw ``(V_H, P_H)`` failed at ~9e-11) and matches the whole-density
    self-operator identity across smooth, oscillatory (``k = 4``), and
    full-degree densities.
    """
    from numpy.polynomial.chebyshev import chebvander

    xi, w1, _, _ = _build_1d_gl_to_cheb(q)
    pts = np.stack(
        [g.ravel() for g in np.meshgrid(xi, xi, xi, indexing="ij")], axis=0
    )
    w = np.einsum("i,j,k->ijk", w1, w1, w1).ravel()
    modes = select_chebyshev_mode_indices(3, q, "max")
    deg_h = _default_harm_deg(3, q, 2)

    if kernel_kind == "laplace":
        knl = sk.LaplaceKernel(3)
        kkw, sigma_hat, out_dt = {}, 0.0, np.dtype(np.float64)
    elif kernel_kind == "yukawa":
        knl = sk.YukawaKernel(3)
        kkw, sigma_hat, out_dt = {"lam": param}, param**2, np.dtype(np.float64)
    else:
        knl = sk.HelmholtzKernel(3)
        kkw, sigma_hat, out_dt = {"k": param}, -(param**2), np.dtype(np.complex128)

    loc_h = sel.LinearPDEConformingVolumeTaylorLocalExpansion(
        knl, deg_h, use_rscale=True
    )
    h_par = [_mode_parity(mi) for mi in loc_h.get_coefficient_identifiers()]
    v_h = _eval_conforming_taylor_basis_numpy(
        loc_h, knl, pts, 1.0, kernel_extra_kwargs=kkw, out_dtype=out_dt
    )
    assert v_h is not None
    if kernel_kind == "yukawa":
        assert v_h.dtype == np.float64

    _p_h, q_orth, p_orth, _q_par = _build_equilibrated_projector_with_orthonormal(
        v_h, w, deg_h, q, 3, col_parities=h_par
    )
    # Orthonormal projector is well-conditioned (P_orth @ Q_orth == I)
    assert np.max(np.abs(p_orth @ q_orth - np.eye(q_orth.shape[1]))) < 1e-12

    p_act, r_act, p_mut, u_mut_map = _strip_muted_bubbles_basis(
        3, modes, pts, sigma_hat=sigma_hat, deriv_alphas=[deriv_alpha]
    )
    s_oh = _build_particular_solver_derivatives(
        3, modes, pts, sigma_hat=sigma_hat, deriv_alphas=[deriv_alpha]
    )[deriv_alpha]
    u_mut = u_mut_map[deriv_alpha]
    s_raw = _whole_density_particular_operator(
        s_oh, r_act, p_act, u_mut, p_mut, q_orth, p_orth
    )

    # Exact 2^3-way octant parity folding (would fail at q = 10 with raw V_H, P_H)
    par_flip = _mode_parity(deriv_alpha)
    col_par = [_mode_parity(m) ^ par_flip for m in modes]
    oct_meta = _build_octant_butterfly_meta(fp64_queue, 3, q, np.dtype(np.float64))
    _fold_modal_to_octant_matrix(s_raw, col_par, oct_meta, verify_tol=1e-11)

    # Algebraic identity: S_raw c + Q P (T V - S) R_act P_act c
    #                  == S c + Q P (T V - S) c
    # for any T V satisfying T V M_mut = U_mut. Construct such a T V_raw
    # directly: T V_raw = (S + H_rem) R_act P_act + U_mut P_mut.
    rng = np.random.default_rng(2026 + q)
    h_rem = q_orth @ rng.standard_normal((q_orth.shape[1], r_act.shape[1]))
    s_act = s_oh @ r_act
    tv_raw = (s_act + h_rem) @ p_act + u_mut @ p_mut
    self_core_act = p_orth @ (tv_raw @ r_act - s_act)

    v_axes = [chebvander(2.0 * pts[a], q - 1) for a in range(3)]
    v_raw = np.column_stack(
        [np.prod([v_axes[a][:, m[a]] for a in range(3)], axis=0) for m in modes]
    )
    c_raw_from_nodal = np.linalg.inv(v_raw)

    x, y, z = pts[0], pts[1], pts[2]
    test_fields = [
        np.sin(4.0 * x + 0.3) * np.cos(4.0 * y - 0.5) * np.cos(4.0 * z + 0.2),
        np.exp(-30.0 * (x * x + y * y + z * z)),
        (x + 0.3 * y - 0.2 * z) ** (q - 1) + (0.5 * x - y + 0.4 * z) ** (q - 2),
    ]
    for f_nodal in test_fields:
        c = c_raw_from_nodal @ f_nodal
        u_stripped = s_raw @ c + q_orth @ (self_core_act @ (p_act @ c))
        u_whole = s_oh @ c + q_orth @ (p_orth @ ((tv_raw - s_oh) @ c))
        rel_diff = float(np.max(np.abs(u_stripped - u_whole))) / max(
            float(np.max(np.abs(u_whole))), 1e-30
        )
        assert rel_diff < 1e-12, f"q={q} {kernel_kind}: rel_diff={rel_diff:.2e}"

    # At q = 10, verify orthonormal Q_orth @ P_orth avoids the ~1e-8 raw-basis
    # cancellation on a smooth external harmonic field.
    if q == 10 and kernel_kind == "laplace":
        src = np.array([[1.5], [0.3], [-0.2]])
        u_harm = 1.0 / (4.0 * np.pi * np.linalg.norm(pts - src, axis=0))
        err_orth = float(
            np.max(np.abs(q_orth @ (p_orth @ u_harm) - u_harm))
            / np.max(np.abs(u_harm))
        )
        assert err_orth < 1e-11, f"q=10 orthonormal projection error {err_orth:.2e}"


# ---------------------------------------------------------------------------
# Real 3D Yukawa fp32 / ComplexWarning & low-rank SVD regression tests
# ---------------------------------------------------------------------------


def test_real_yukawa_svd_and_basis_stay_real_without_complex_warning():
    """Real 3D Yukawa Taylor basis and low-rank orbit SVD stay in real
    arithmetic with zero ``ComplexWarning`` and no complex-phase energy loss.
    """
    from volumential.fmm.pde_conforming._projected_cache import (
        _svd_compress_orbit_matrix,
    )
    from volumential.fmm.pde_conforming.engine import (
        _coerce_real_if_real_dtype,
        _factorize_orbit_low_rank,
    )

    q = 6
    xi, _, _, _ = _build_1d_gl_to_cheb(q)
    pts = np.stack(
        [g.ravel() for g in np.meshgrid(xi, xi, xi, indexing="ij")], axis=0
    )
    knl = sk.YukawaKernel(3)
    loc_h = sel.LinearPDEConformingVolumeTaylorLocalExpansion(
        knl, 6, use_rscale=True
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        v_h = _eval_conforming_taylor_basis_numpy(
            loc_h,
            knl,
            0.5 * pts,
            0.5,
            kernel_extra_kwargs={"lam": 2.0},
            out_dtype=np.dtype(np.float64),
        )
    assert v_h is not None and v_h.dtype == np.float64
    assert not [
        c for c in caught if issubclass(c.category, np.exceptions.ComplexWarning)
    ]

    # A real low-rank matrix arriving with complex128 dtype (imag == 0) must
    # factorize in real arithmetic so separate fp32 casts of U and V do not
    # drop -Im(U) @ Im(V) and destroy half the signal.
    rng = np.random.default_rng(42)
    a_true = rng.standard_normal((120, 12))
    b_true = rng.standard_normal((12, 100))
    m_real = a_true @ b_true
    m_cplx_zero = m_real.astype(np.complex128)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _factorize_orbit_low_rank(
            m_cplx_zero,
            None,
            inv_scale_factor=1.0,
            svd_tol=1e-7,
            svd_rank_ratio=0.65,
            n_src=120,
            n_tgt_H=100,
        )
        assert res is not None
        a_l, b_l, r_val = res
        assert r_val == 12
        assert a_l.dtype == np.float64 and b_l.dtype == np.float64
        recon_f32 = a_l.astype(np.float32) @ (b_l @ m_real).astype(np.float32)
        rel_err = float(np.linalg.norm(recon_f32 - m_real) / np.linalg.norm(m_real))
        assert rel_err < 1e-6, f"fp32 SVD reconstruction error {rel_err:.2e}"

        uv = _svd_compress_orbit_matrix(
            m_cplx_zero,
            svd_tol=1e-7,
            svd_rank_ratio=0.65,
            out_dtype=np.dtype(np.float32),
        )
        assert uv is not None
        u_o, v_o = uv
        assert u_o.dtype == np.float32 and v_o.dtype == np.float32
        rel_err_o = float(
            np.linalg.norm(u_o @ v_o - m_real) / np.linalg.norm(m_real)
        )
        assert rel_err_o < 1e-6, f"orbit SVD fp32 error {rel_err_o:.2e}"
    assert not [
        c for c in caught if issubclass(c.category, np.exceptions.ComplexWarning)
    ]

    # Non-negligible imaginary part must fail loudly for a real target dtype.
    with pytest.raises(ValueError, match="imaginary part"):
        _coerce_real_if_real_dtype(
            np.array([[1.0 + 1e-3j]]), np.dtype(np.float32), label="test"
        )


def test_3d_yukawa_q6_fp32_tol1e6_accurate_and_zero_complex_warning(
    fp64_queue, shared_table_cache
):
    """3D Yukawa ``q = 6, tol = 1e-6`` (``fp32``) via ``ExpM2L`` with
    ``pde_conforming="auto"`` reaches ``< 1e-6`` relative L2 error and emits
    zero ``ComplexWarning`` (regression for the ~4.6e-2--8.2e-2 complex-phase
    SVD cast bug).
    """
    from volumential.fmm.exp_m2l import make_exp_m2l_solver

    ctx = fp64_queue.context
    q, nlevels = 6, 2
    mesh = MeshGen3D(q, nlevels, a=-1.0, b=1.0, queue=fp64_queue)
    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, fp64_queue, 3, q, mesh, a=-1.0, b=1.0
    )
    pts = np.stack([q_pts[d].get(fp64_queue) for d in range(3)], axis=0)
    w = q_w.get(fp64_queue)
    # Smooth Gaussian well-resolved on nlevels=2 (h = 1.0 on [-1, 1]^3)
    f = np.exp(-6.0 * np.sum(pts * pts, axis=0))
    f_dev = cla.to_device(fp64_queue, f.astype(np.float64))
    sw_dev = cla.to_device(fp64_queue, (f * w).astype(np.float64))

    knl = sk.YukawaKernel(3)
    kkw = {"lam": 2.0}
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=6, radial_quad_order=12
    )
    tbl = shared_table_cache(
        3,
        "Yukawa",
        q,
        source_box_level=nlevels - 1,
        root_extent=2.0,
        dtype=np.float64,
        queue=fp64_queue,
        sumpy_knl=knl,
        build_config=cfg,
        lam=2.0,
    )

    s_ref = make_exp_m2l_solver(
        fp64_queue,
        trav,
        quad_order=q,
        near_field_table=tbl,
        kernel=knl,
        kernel_extra_kwargs=kkw,
        tol=1e-8,
        pde_conforming="auto",
    )
    u_ref = np.asarray(s_ref.solve(sw_dev, f_dev).get(fp64_queue))
    del s_ref
    gc.collect()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s_f32 = make_exp_m2l_solver(
            fp64_queue,
            trav,
            quad_order=q,
            near_field_table=tbl,
            kernel=knl,
            kernel_extra_kwargs=kkw,
            tol=1e-6,
            pde_conforming="auto",
        )
        u_f32 = np.asarray(s_f32.solve(sw_dev, f_dev).get(fp64_queue))

    cplx_warns = [
        c for c in caught if issubclass(c.category, np.exceptions.ComplexWarning)
    ]
    assert not cplx_warns, f"Unexpected ComplexWarning(s): {cplx_warns}"
    eng = s_f32._pde_conforming_engine
    assert eng is not None and eng.precision_mode == "fp32"
    assert eng.dtype == np.dtype(np.float32)
    rel_l2 = float(np.linalg.norm(u_f32 - u_ref) / np.linalg.norm(u_ref))
    assert rel_l2 < 1e-6, f"Yukawa q=6 fp32 rel_l2={rel_l2:.3e} >= 1e-6"
