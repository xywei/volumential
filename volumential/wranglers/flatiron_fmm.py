# SPDX-License-Identifier: MIT
"""Flatiron ``fmm2dpy`` / ``fmm3dpy`` volume-FMM bridge (plus optional ``finufft`` hook).

Connects Flatiron Institute's point-particle FMM libraries (``fmm2dpy`` and
``fmm3dpy``) — or any compatible callable backend — to Volumential's
precomputed singular volume near-field tables via a **single fused Loopy List 1
pass**.

For a volume potential

.. math::

    u(\\mathbf{x}_i) = \\int_\\Omega G(\\mathbf{x}_i - \\mathbf{y})
        f(\\mathbf{y}) \\, d\\mathbf{y},

the Flatiron point FMM evaluates the punctured point-quadrature sum

.. math::

    u_{\\mathrm{pt}}(\\mathbf{x}_i)
    = \\sum_{j \\neq i} G(\\mathbf{x}_i - \\mathbf{x}_j) w_j f_j,

and :class:`FusedPointQuadList1Correction` replaces all List 1 point-quadrature
interactions with Volumential's singular volume table :math:`T^{(G)}` in one
portable transformed Loopy canonical-orbit pass (:mod:`volumential.wranglers.list1_gemm`)
using the fused per-orbit correction matrix

.. math::

    M^{\\mathrm{corr}}_{\\ell_s, c_0}[s, t]
    = T^{(G)}_{\\ell_s, c_0}[s, t] - M^{\\mathrm{pt}}_{\\ell_s, c_0}[s, t],

where :math:`M^{\\mathrm{pt}}[s, t] = G(\\mathbf{x}_t - \\mathbf{y}_s) w_s`
for non-self pairs (and for :math:`s \\neq t` on self boxes) and
:math:`M^{\\mathrm{pt}}[t, t] = 0` on self boxes.

Supported kernels and normalizations
------------------------------------
Volumential uses physical free-space Green's functions:

* **2D Laplace** (``fmm2dpy.lfmm2d``): :math:`G(r) = -\\frac{1}{2\\pi}\\ln r`
  (Flatiron ``lfmm2d`` evaluates :math:`\\ln r`, scale factor :math:`-\\frac{1}{2\\pi}`).
* **3D Laplace** (``fmm3dpy.lfmm3d``): :math:`G(r) = \\frac{1}{4\\pi r}`
  (Flatiron ``lfmm3d`` evaluates :math:`\\frac{1}{r}` in v1.x or
  :math:`\\frac{1}{4\\pi r}` in v2.1+).
* **2D Helmholtz** (``fmm2dpy.hfmm2d``): :math:`G(r) = \\frac{i}{4} H_0^{(1)}(kr)`
  (Flatiron ``hfmm2d`` evaluates :math:`H_0^{(1)}(kr)` or
  :math:`\\frac{i}{4} H_0^{(1)}(kr)`).
* **3D Helmholtz** (``fmm3dpy.hfmm3d``): :math:`G(r) = \\frac{e^{ikr}}{4\\pi r}`
  (Flatiron ``hfmm3d`` evaluates :math:`\\frac{e^{ikr}}{r}` in v1.x or
  :math:`\\frac{e^{ikr}}{4\\pi r}` in v2.1+).
* **2D Biharmonic** (``fmm2dpy.bhfmm2d`` via
  :func:`make_bhfmm2d_scalar_adapter`, or a custom scalar ``backend=``
  callable): :math:`G(r) = \\frac{1}{8\\pi} r^2 \\ln r`.  Upstream
  ``fmm2dpy.bhfmm2d`` evaluates the 2-channel complex Goursat kernel
  :math:`v(z) = \\sum_{j \\neq i} [2 c_{j,1} \\ln|z - z_j| + c_{j,2} (z - z_j)/\\overline{(z - z_j)}]`;
  the native adapter expands
  :math:`|\\tilde{\\mathbf{x}}_i - \\tilde{\\mathbf{x}}_j|^2 = |\\tilde{\\mathbf{x}}_i|^2 - 2\\tilde{\\mathbf{x}}_i \\cdot \\tilde{\\mathbf{x}}_j + |\\tilde{\\mathbf{x}}_j|^2`
  about the bounding-box center and packs the four real logarithmic sums into
  two complex ``c1`` densities (``c2 = 0``, ``nd = 2``), recovering the exact
  scalar :math:`r^2 \\ln r` potential with zero :math:`\\ln r`, constant, or
  anisotropic contamination.
* **2D / 3D Stokes** (``fmm2dpy.stfmm2d`` / ``fmm3dpy.stfmm3d``):
  :math:`G_{ij}(\\mathbf{r}) = \\frac{s}{4\\pi\\mu}(-\\delta_{ij}\\ln r + r_i r_j / r^2)` in 2D and
  :math:`G_{ij}(\\mathbf{r}) = \\frac{s}{8\\pi\\mu}(\\delta_{ij}/r + r_i r_j / r^3)` in 3D,
  auto-matching the sign :math:`s \\in \\{+1, -1\\}` of the supplied near-field tables.

With ``backend_scale="auto"`` (the default), a lightweight two-point calibration
probe automatically reconciles any library version normalization difference
(e.g. ``fmm3dpy`` v1.x vs v2.1+ or ``hfmm2d`` conventions).
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.special import hankel1

import pyopencl as cl
import pyopencl.array as cla

from volumential.nearfield_potential_table import NearFieldInteractionTable
from volumential.wranglers.box_layout import _compute_box_local_ids
from volumential.wranglers.list1_gemm import (
    GroupedOrbitMatrices,
    build_grouped_orbit_matrices,
    build_list1_loopy_plan,
    execute_list1_loopy,
    upload_grouped_orbit_matrices,
)
from volumential.wranglers.table_data import _prepare_table_data_and_entry_map


def _normalize_table_list(
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
) -> list[NearFieldInteractionTable]:
    """Normalize a single table or sequence of tables into a non-empty list."""
    if isinstance(near_field_table, NearFieldInteractionTable):
        return [near_field_table]
    tables = list(near_field_table)
    if not tables:
        raise ValueError("near_field_table cannot be empty")
    for tbl in tables:
        if not isinstance(tbl, NearFieldInteractionTable):
            raise TypeError(
                "near_field_table entries must be NearFieldInteractionTable instances, "
                f"got {type(tbl).__name__}"
            )
    return tables


def _unpack_raw_orbit_matrices(
    tables: list[NearFieldInteractionTable],
    eval_dtype: np.dtype,
) -> GroupedOrbitMatrices:
    """Unpack canonical-orbit matrices from *tables* into host arrays."""
    table0 = tables[0]
    distinct_numbers = {
        int(cvc) for vec in table0.interaction_case_vecs for cvc in vec
    }
    lo = min(distinct_numbers)
    hi = max(distinct_numbers)
    base = hi - lo + 1
    shift = -lo

    (
        table_data_combined,
        mode_nmlz_combined,
        exterior_mode_nmlz_combined,
        table_entry_ids,
        table_entry_scales,
        reconstruction_info,
    ) = _prepare_table_data_and_entry_map(tables)

    if table_data_combined.dtype != eval_dtype:
        table_data_combined = table_data_combined.astype(eval_dtype)
    if mode_nmlz_combined.dtype != eval_dtype:
        mode_nmlz_combined = mode_nmlz_combined.astype(eval_dtype)
    if exterior_mode_nmlz_combined.dtype != eval_dtype:
        exterior_mode_nmlz_combined = exterior_mode_nmlz_combined.astype(eval_dtype)

    symmetry_maps = None
    if reconstruction_info["kind"] == "dense":
        raw_sym = table0._get_online_symmetry_maps()
        mode_case_scale = raw_sym.get("mode_case_scale")
        if mode_case_scale is None:
            mode_case_scale = np.ones(
                (table0.n_q_points, table0.n_cases), dtype=eval_dtype
            )
        elif mode_case_scale.dtype != eval_dtype:
            mode_case_scale = mode_case_scale.astype(eval_dtype)
        if table_entry_scales.dtype != eval_dtype:
            table_entry_scales = table_entry_scales.astype(eval_dtype)
        symmetry_maps = {
            "mode_qpoint_map": np.asarray(raw_sym["mode_qpoint_map"], dtype=np.int32),
            "mode_case_map": np.asarray(raw_sym["mode_case_map"], dtype=np.int32),
            "mode_case_scale": np.asarray(mode_case_scale, dtype=eval_dtype),
        }

    return build_grouped_orbit_matrices(
        table0=table0,
        table_data_combined=table_data_combined,
        mode_nmlz_combined=mode_nmlz_combined,
        exterior_mode_nmlz_combined=exterior_mode_nmlz_combined,
        reconstruction_info=reconstruction_info,
        table_entry_ids=table_entry_ids,
        table_entry_scales=table_entry_scales,
        symmetry_maps=symmetry_maps,
        base=base,
        shift=shift,
    )

_SUPPORTED_FLATIRON_KERNELS: dict[tuple[str, int], tuple[str, tuple[str, ...]]] = {
    ("laplace", 2): ("fmm2dpy", ("lfmm2d",)),
    ("helmholtz", 2): ("fmm2dpy", ("hfmm2d",)),
    ("stokes", 2): ("fmm2dpy", ("stfmm2d",)),
    ("biharmonic", 2): ("fmm2dpy", ("bhfmm2d",)),
    ("laplace", 3): ("fmm3dpy", ("lfmm3d",)),
    ("helmholtz", 3): ("fmm3dpy", ("hfmm3d",)),
    ("stokes", 3): ("fmm3dpy", ("stfmm3d",)),
}


def _to_host_array(ary: Any, queue: cl.CommandQueue) -> np.ndarray:
    if isinstance(ary, cla.Array):
        return np.asarray(ary.get(queue))
    return np.asarray(ary)


def _normalize_kernel_name(kernel: Any, dim: int | None) -> tuple[str, int]:
    """Normalize a string or Sumpy kernel instance to ``(kernel_name, dim)``."""
    from sumpy.kernel import BiharmonicKernel, HelmholtzKernel, LaplaceKernel

    if isinstance(kernel, str):
        name = kernel.strip().lower()
        if dim is None:
            raise ValueError("dim must be provided when kernel is given as a string")
        return name, int(dim)
    if isinstance(kernel, LaplaceKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "laplace", k_dim
    if isinstance(kernel, HelmholtzKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "helmholtz", k_dim
    if isinstance(kernel, BiharmonicKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "biharmonic", k_dim
    raise ValueError(
        f"Unsupported Flatiron FMM kernel {kernel!r}; expected one of "
        "'laplace', 'helmholtz', 'stokes', 'biharmonic' (or a matching Sumpy kernel)."
    )


def _eval_scalar_green(
    kernel_name: str,
    dim: int,
    dx: np.ndarray,
    *,
    helmholtz_k: float | complex | None = None,
) -> np.ndarray:
    """Evaluate Volumential's physical scalar free-space Green's function on ``dx (dim, M)``."""
    r2 = np.sum(dx * dx, axis=0)
    r = np.sqrt(r2)
    if kernel_name == "laplace":
        if dim == 2:
            return (-0.5 / math.pi) * np.log(r)
        return (0.25 / math.pi) / r
    if kernel_name == "helmholtz":
        assert helmholtz_k is not None
        if dim == 2:
            return 0.25j * hankel1(0, helmholtz_k * r)
        return np.exp(1j * helmholtz_k * r) / (4.0 * math.pi * r)
    if kernel_name == "biharmonic":
        if dim != 2:
            raise ValueError("Biharmonic Flatiron FMM is supported only in 2D")
        return (0.125 / math.pi) * r2 * np.log(r)
    raise ValueError(f"Unsupported scalar kernel {kernel_name!r}")


def _eval_stokes_component_green(
    dim: int,
    i: int,
    j: int,
    dx: np.ndarray,
    *,
    mu: float = 1.0,
    sign: float = 1.0,
) -> np.ndarray:
    """Evaluate Stokeslet velocity component ``(i, j)`` on ``dx (dim, M)``."""
    r2 = np.sum(dx * dx, axis=0)
    r = np.sqrt(r2)
    if dim == 2:
        coeff = sign / (4.0 * math.pi * mu)
        val = (dx[i] * dx[j]) / r2
        if i == j:
            val = val - np.log(r)
        return coeff * val
    coeff = sign / (8.0 * math.pi * mu)
    val = (dx[i] * dx[j]) / (r * r2)
    if i == j:
        val = val + 1.0 / r
    return coeff * val


def _extract_pot_array(res: Any) -> np.ndarray:
    """Extract the potential array from a Flatiron FMM output object or raw ndarray."""
    ier = getattr(res, "ier", None)
    if ier is not None and np.any(np.asarray(ier) != 0):
        raise RuntimeError(
            f"Flatiron FMM backend failed with nonzero error code ier={ier!r}"
        )
    if hasattr(res, "pot") and res.pot is not None:
        return np.asarray(res.pot)
    if hasattr(res, "vel") and res.vel is not None:
        return np.asarray(res.vel)
    return np.asarray(res)


def _extract_table_kernel_provenance(
    table: NearFieldInteractionTable,
) -> tuple[str | None, dict[str, complex]]:
    """Extract ``(kernel_family, param_dict)`` provenance from *table*."""
    family: str | None = None
    params: dict[str, complex] = {}

    raw_params = getattr(table, "_table_kernel_parameters", None)
    if isinstance(raw_params, Mapping):
        for key, val in raw_params.items():
            params[str(key)] = complex(val)

    kfunc = getattr(table, "kernel_func", None)
    if kfunc is not None:
        kf_params = getattr(kfunc, "_parameter_values", None)
        if isinstance(kf_params, Mapping):
            for key, val in kf_params.items():
                params.setdefault(str(key), complex(val))

    # Resolve canonical family from the stored sumpy kernel object first so
    # arbitrary cache identifiers (e.g. "custom-laplace") never override it.
    sknl = getattr(table, "integral_knl", None)
    if sknl is None and kfunc is not None:
        sknl = getattr(kfunc, "_sumpy_knl", None)
    if sknl is not None:
        cname = type(sknl).__name__
        if cname.endswith("Kernel"):
            family = cname[: -len("Kernel")]
        else:
            family = cname

    # Fall back to the cache request tag only when no kernel object is present
    # and the tag itself is a recognized canonical kernel family name.
    if family is None:
        raw_tag = getattr(table, "_table_cache_request_kernel_type", None)
        if isinstance(raw_tag, str):
            tag_norm = raw_tag.strip()
            canonical_tags = {
                "laplace": "Laplace",
                "helmholtz": "Helmholtz",
                "yukawa": "Yukawa",
                "biharmonic": "Biharmonic",
                "stokeslet": "Stokeslet",
            }
            if tag_norm.lower() in canonical_tags:
                family = canonical_tags[tag_norm.lower()]

    return family, params


def _validate_scalar_table_provenance(
    tables: list[NearFieldInteractionTable],
    kernel_name: str,
    *,
    is_complex: bool,
    helmholtz_k: float | complex | None = None,
) -> None:
    """Verify every scalar near-field table matches *(kernel_name, helmholtz_k)*."""
    expected_family = {
        "laplace": "Laplace",
        "helmholtz": "Helmholtz",
        "biharmonic": "Biharmonic",
    }[kernel_name]

    for idx, tbl in enumerate(tables):
        tbl_dtype = np.dtype(getattr(tbl, "dtype", np.float64))
        if is_complex and tbl_dtype.kind != "c":
            raise ValueError(
                f"near_field_table[{idx}] has real dtype {tbl_dtype} for "
                f"complex kernel {kernel_name!r}"
            )
        if not is_complex and tbl_dtype.kind == "c":
            raise ValueError(
                f"near_field_table[{idx}] has complex dtype {tbl_dtype} for "
                f"real kernel {kernel_name!r}"
            )

        tbl_family, tbl_params = _extract_table_kernel_provenance(tbl)
        if tbl_family is None:
            raise ValueError(
                f"near_field_table[{idx}] does not carry kernel provenance metadata; "
                f"cannot verify it matches {expected_family}"
            )
        if tbl_family != expected_family:
            raise ValueError(
                f"near_field_table[{idx}] kernel family {tbl_family!r} does not "
                f"match {kernel_name!r} (expected {expected_family!r})"
            )

        if kernel_name == "helmholtz":
            assert helmholtz_k is not None
            k_target = complex(helmholtz_k)
            if "k" not in tbl_params:
                raise ValueError(
                    f"near_field_table[{idx}] does not record Helmholtz parameter 'k'; "
                    f"cannot verify it matches helmholtz_k={k_target}"
                )
            tval = complex(tbl_params["k"])
            if abs(tval - k_target) > 1e-12 * max(1.0, abs(k_target)):
                raise ValueError(
                    f"near_field_table[{idx}] parameter k={tval} does not match "
                    f"helmholtz_k={k_target}"
                )


def _validate_stokes_table_provenance(
    stokes_tables: dict[tuple[int, int], list[NearFieldInteractionTable]],
    dim: int,
    *,
    mu: float,
    stokes_sign: float,
) -> None:
    """Verify every Stokes component table matches component ``(i, j)``, ``mu``, and sign."""
    dx_probe = (
        np.array([2.0, 1.3], dtype=np.float64)
        if dim == 2
        else np.array([2.0, 1.3, 0.7], dtype=np.float64)
    )
    probe_tuple = tuple(float(v) for v in dx_probe)
    for i in range(dim):
        for j in range(dim):
            ref_val = float(
                _eval_stokes_component_green(
                    dim, i, j, dx_probe[:, None], mu=mu, sign=stokes_sign
                )[0]
            )
            for idx, tbl in enumerate(stokes_tables[(i, j)]):
                tbl_dtype = np.dtype(getattr(tbl, "dtype", np.float64))
                if tbl_dtype.kind == "c":
                    raise ValueError(
                        f"Stokes near_field_table[({i}, {j})][{idx}] has complex "
                        f"dtype {tbl_dtype}; expected real dtype"
                    )
                kfunc = getattr(tbl, "kernel_func", None)
                if kfunc is not None:
                    val = float(np.real(kfunc(*probe_tuple)))
                    if abs(val - ref_val) > 1e-6 * max(abs(ref_val), 1e-12):
                        raise ValueError(
                            f"Stokes near_field_table[({i}, {j})][{idx}] kernel_func"
                            f"{probe_tuple}={val!r} does not match expected Stokeslet "
                            f"component ({i}, {j}) value {ref_val!r} for mu={mu}, "
                            f"stokes_sign={stokes_sign}"
                        )
                else:
                    tbl_family, tbl_params = _extract_table_kernel_provenance(tbl)
                    if tbl_family is None or "stokes" not in tbl_family.lower():
                        raise ValueError(
                            f"Stokes near_field_table[({i}, {j})][{idx}] has neither "
                            "kernel_func nor Stokes provenance metadata"
                        )
                    if "mu" in tbl_params:
                        t_mu = float(np.real(tbl_params["mu"]))
                        if abs(t_mu - mu) > 1e-12 * max(1.0, abs(mu)):
                            raise ValueError(
                                f"Stokes near_field_table[({i}, {j})][{idx}] parameter "
                                f"mu={t_mu} does not match solver mu={mu}"
                            )


class FusedPointQuadList1Correction:
    """Portable device-resident fused ``(M_vol - M_pt_quad)`` Loopy List 1 corrector.

    Shared by :class:`FlatironFMMVolumeSolver` and
    :class:`~volumential.dmk.pydmk_backend.PyDMKVolumeSolver`.  Precomputes, for
    every active source leaf level and every canonical List 1 orbit, the exact
    difference between Volumential's singular volume integral matrix and the
    punctured Gauss--Legendre point-quadrature matrix:

    .. math::

        M^{\\mathrm{corr}}_{\\ell_s, c_0}[s, t]
        = T^{(G)}_{\\ell_s, c_0}[s, t]
          - \\begin{cases}
              0 & \\text{self box and } s = t, \\\\
              G(\\mathbf{x}_t - \\mathbf{y}_s) w_s & \\text{otherwise},
            \\end{cases}

    and applies it on device in a single transformed Loopy pass via
    :func:`~volumential.wranglers.list1_gemm.execute_list1_loopy`.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        near_field_table: (
            NearFieldInteractionTable | Sequence[NearFieldInteractionTable]
        ),
        eval_kernel_fn: Callable[[np.ndarray], np.ndarray],
        *,
        eval_dtype: np.dtype,
        scale_rule: str = "none",
        scaling_power: float = 2.0,
        log_coeff: float = 0.0,
        quad_order: int | None = None,
        potential_kind: int = 1,
        transform: str = "auto",
        case_encoding_bias: float = 1e-4,
    ) -> None:
        if potential_kind not in (1, 2):
            raise ValueError(f"potential_kind must be 1 or 2, got {potential_kind!r}")
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'"
            )
        if scale_rule not in ("none", "homogeneous", "log_const", "biharmonic_2d"):
            raise ValueError(f"unknown scale_rule={scale_rule!r}")

        tables = _normalize_table_list(near_field_table)
        table0 = tables[0]
        dim = int(table0.dim)
        q_order = int(table0.quad_order) if quad_order is None else int(quad_order)
        table0_extent = float(table0.source_box_extent)
        for idx, tbl in enumerate(tables):
            if not tbl.is_built:
                raise RuntimeError(
                    "NearFieldInteractionTable must be built before passing to "
                    "FusedPointQuadList1Correction"
                )
            if int(tbl.dim) != dim or int(tbl.quad_order) != q_order:
                raise ValueError(
                    f"near_field_table[{idx}] has dim={tbl.dim}, "
                    f"quad_order={tbl.quad_order}; expected dim={dim}, "
                    f"quad_order={q_order}"
                )
            expected_ext = table0_extent * (0.5**idx)
            if abs(float(tbl.source_box_extent) - expected_ext) > 1e-12 * max(
                expected_ext, 1.0
            ):
                raise ValueError(
                    f"near_field_table[{idx}] extent {tbl.source_box_extent} != "
                    f"expected dyadic extent {expected_ext}"
                )

        if potential_kind == 2:
            for idx, tbl in enumerate(tables):
                ext_vals = np.asarray(tbl.kernel_exterior_normalizers)
                if (
                    ext_vals.shape != (tbl.n_q_points,)
                    or not np.all(np.isfinite(ext_vals))
                    or np.any(ext_vals.imag != 0)
                    or np.any(ext_vals.real <= 0)
                ):
                    raise ValueError(
                        f"near_field_table[{idx}] requires finite, real, positive "
                        "kernel_exterior_normalizers at every target for "
                        "potential_kind=2; call build_kernel_exterior_normalizer_table"
                    )

        self.queue = queue
        self.dim = dim
        self.quad_order = q_order
        self.n_q = int(table0.n_q_points)
        self.potential_kind = int(potential_kind)
        self.transform = transform
        self.eval_dtype = np.dtype(eval_dtype)

        raw_orbit = _unpack_raw_orbit_matrices(tables, self.eval_dtype)
        canon_cases = raw_orbit.canon_cases
        assert canon_cases is not None

        root_extent = float(tree.root_extent)
        box_levels = _to_host_array(tree.box_levels, queue).astype(np.int32)
        box_centers = _to_host_array(tree.box_centers, queue).astype(np.float64)
        box_target_starts = _to_host_array(tree.box_target_starts, queue).astype(np.int64)
        raw_counts = _to_host_array(tree.box_target_counts_nonchild, queue).astype(
            np.int32
        )
        aligned_nboxes = int(box_centers.shape[1])
        counts_nonchild = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_nonchild[: len(raw_counts)] = raw_counts

        target_boxes = _to_host_array(trav.target_boxes, queue).astype(np.int32)
        starts = _to_host_array(trav.neighbor_source_boxes_starts, queue).astype(np.int64)
        lists = _to_host_array(trav.neighbor_source_boxes_lists, queue).astype(np.int32)

        active_src_boxes = (
            lists[counts_nonchild[lists] > 0]
            if lists.size
            else target_boxes[counts_nonchild[target_boxes] > 0]
        )
        max_tree_lev = int(np.max(box_levels)) if box_levels.size else 0
        if active_src_boxes.size:
            min_src_lev = int(np.min(box_levels[active_src_boxes]))
            max_src_lev = int(np.max(box_levels[active_src_boxes]))
        else:
            min_src_lev = max_tree_lev
            max_src_lev = max_tree_lev

        table_starting_level = int(round(math.log2(root_extent / table0_extent)))

        # Canonical source & target coordinates at table0_extent
        y_s_ref = np.asarray(table0.q_points, dtype=np.float64)  # (n_q, dim)
        case_target_pts_ref = np.asarray(
            table0._get_case_target_points(), dtype=np.float64
        )  # (dim, n_cases, n_q)

        # Match tensor-product Gauss-Legendre weights to table0.q_points ordering
        gl_x, gl_w = np.polynomial.legendre.leggauss(q_order)
        xi_1d = 0.5 * gl_x
        w_1d = 0.5 * gl_w
        pts_tbl_unit = y_s_ref / table0_extent - 0.5
        w_tbl_unit = np.ones(self.n_q, dtype=np.float64)
        for ax in range(dim):
            idx_ax = np.argmin(
                np.abs(pts_tbl_unit[:, ax : ax + 1] - xi_1d[None, :]), axis=1
            )
            w_tbl_unit *= w_1d[idx_ax]
        w_table0_ref = (table0_extent**dim) * w_tbl_unit

        n_orbits = int(len(canon_cases))
        self_orbits = {
            o_idx
            for o_idx, c0_raw in enumerate(canon_cases.tolist())
            if all(int(v) == 0 for v in table0.interaction_case_vecs[int(c0_raw)])
        }
        self.self_orbit_indices = frozenset(self_orbits)
        self.min_src_lev = min_src_lev
        self.max_src_lev = max_src_lev

        n_active_levs = max_src_lev - min_src_lev + 1
        vol_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        pt_quad_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        fused_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        fused_mode_nmlz = np.empty((n_active_levs, self.n_q), dtype=self.eval_dtype)
        fused_ext_nmlz = np.zeros((n_active_levs, self.n_q), dtype=self.eval_dtype)

        off_diag = ~np.eye(self.n_q, dtype=bool)

        for lev_idx, ell_s in enumerate(range(min_src_lev, max_src_lev + 1)):
            b_s = root_extent * (0.5**ell_s)
            ratio = b_s / table0_extent
            w_s = (b_s**dim) * w_tbl_unit

            if len(tables) > 1:
                t_idx = ell_s - table_starting_level
                if t_idx < 0 or t_idx >= len(tables):
                    raise ValueError(
                        f"near_field_table covers levels "
                        f"[{table_starting_level}, {table_starting_level + len(tables) - 1}], "
                        f"missing active leaf level {ell_s}"
                    )
                if abs(float(tables[t_idx].source_box_extent) - b_s) > 1e-12 * b_s:
                    raise ValueError(
                        f"near_field_table[{t_idx}] extent "
                        f"{tables[t_idx].source_box_extent} != box extent {b_s}"
                    )
                t_g = raw_orbit.canonical_matrices[t_idx].astype(
                    self.eval_dtype, copy=True
                )
                ext_s = raw_orbit.exterior_mode_nmlz[t_idx].astype(
                    self.eval_dtype, copy=True
                )
            else:
                if scale_rule == "none":
                    if abs(ratio - 1.0) > 1e-12:
                        raise ValueError(
                            f"Single near_field_table was built at "
                            f"source_box_extent={table0_extent}, which does not "
                            f"match active leaf extent {b_s} (level {ell_s}). "
                            "Pass a per-level list of tables covering all leaf levels."
                        )
                    t_g = raw_orbit.canonical_matrices[0].astype(
                        self.eval_dtype, copy=True
                    )
                    ext_s = raw_orbit.exterior_mode_nmlz[0].astype(
                        self.eval_dtype, copy=True
                    )
                elif scale_rule == "homogeneous":
                    scale = ratio**scaling_power
                    t_g = (
                        raw_orbit.canonical_matrices[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                    ext_s = (
                        raw_orbit.exterior_mode_nmlz[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                elif scale_rule == "log_const":
                    scale = ratio**scaling_power
                    t_g = (
                        raw_orbit.canonical_matrices[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                    if ratio != 1.0 and log_coeff != 0.0:
                        disp = log_coeff * scale * math.log(ratio)
                        t_g = t_g + disp * w_table0_ref[None, :, None]
                    ext_s = (
                        raw_orbit.exterior_mode_nmlz[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                else:
                    # 2D Biharmonic: G(alpha r) = alpha^2 G(r) + alpha^2 log(alpha) r^2 / (8*pi)
                    # Integrated over alpha B_0 (d(alpha y) = alpha^2 dy): net factor alpha^4.
                    scale = ratio**4
                    t_g = (
                        raw_orbit.canonical_matrices[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                    if ratio != 1.0:
                        disp_coeff = (0.125 / math.pi) * scale * math.log(ratio)
                        # Exact integral int_{B_0} ||x_t - y||^2 l_s(y) dy equals
                        # ||x_t - y_s||^2 * w_{0,s} for all q >= 2 (exact GL of degree q+1 <= 2q-1),
                        # and adds dim * b_0^2 / 12 * w_{0,s} for q == 1.
                        q1_extra = (
                            (dim * (table0_extent**2) / 12.0) if q_order == 1 else 0.0
                        )
                        for o_idx, c0_raw in enumerate(canon_cases.tolist()):
                            x_t_ref = case_target_pts_ref[:, int(c0_raw), :].T
                            dx_ref = x_t_ref[None, :, :] - y_s_ref[:, None, :]
                            r2_ref = np.sum(dx_ref * dx_ref, axis=2) + q1_extra
                            t_g[o_idx] = (
                                t_g[o_idx] + disp_coeff * r2_ref * w_table0_ref[:, None]
                            )
                    ext_s = (
                        raw_orbit.exterior_mode_nmlz[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )

            fused_mode_nmlz[lev_idx] = w_s.astype(self.eval_dtype)
            if self.potential_kind == 2:
                fused_ext_nmlz[lev_idx] = ext_s

            for o_idx, c0_raw in enumerate(canon_cases.tolist()):
                c0 = int(c0_raw)
                x_t_ref = case_target_pts_ref[:, c0, :].T  # (n_q, dim)
                dx_st = (
                    ratio * (x_t_ref[None, :, :] - y_s_ref[:, None, :])
                ).transpose(2, 0, 1)  # (dim, n_q, n_q)

                if o_idx in self_orbits:
                    g_vals = np.zeros((self.n_q, self.n_q), dtype=self.eval_dtype)
                    g_vals[off_diag] = np.asarray(
                        eval_kernel_fn(np.ascontiguousarray(dx_st[:, off_diag])),
                        dtype=self.eval_dtype,
                    )
                else:
                    g_vals = np.asarray(
                        eval_kernel_fn(np.ascontiguousarray(dx_st.reshape(dim, -1))),
                        dtype=self.eval_dtype,
                    ).reshape(self.n_q, self.n_q)

                m_pt = g_vals * w_s[:, None]
                vol_mats[lev_idx, o_idx] = t_g[o_idx]
                pt_quad_mats[lev_idx, o_idx] = m_pt
                fused_mats[lev_idx, o_idx] = t_g[o_idx] - m_pt

        self.canonical_vol_matrices = vol_mats
        self.canonical_pt_quad_matrices = pt_quad_mats
        self.canonical_corr_matrices = fused_mats

        self.orbit_data = GroupedOrbitMatrices(
            canonical_matrices=np.ascontiguousarray(fused_mats),
            case_to_orbit=raw_orbit.case_to_orbit,
            case_fwd_perm=raw_orbit.case_fwd_perm,
            case_inv_perm=raw_orbit.case_inv_perm,
            case_sign=raw_orbit.case_sign,
            mode_nmlz=np.ascontiguousarray(fused_mode_nmlz),
            exterior_mode_nmlz=np.ascontiguousarray(fused_ext_nmlz),
            case_indices=raw_orbit.case_indices,
            encoding_base=raw_orbit.encoding_base,
            encoding_shift=raw_orbit.encoding_shift,
            n_q_points=self.n_q,
            n_tables=n_active_levs,
            dim=dim,
            canon_cases=canon_cases,
        )
        self.orbit_dev = upload_grouped_orbit_matrices(queue, self.orbit_data)

        particle_local_ids = _compute_box_local_ids(queue, tree, self.n_q)
        list1_plan = build_list1_loopy_plan(
            queue=queue,
            orbit_data=self.orbit_data,
            box_centers=box_centers,
            box_levels=box_levels,
            box_target_starts=box_target_starts,
            box_target_counts=counts_nonchild,
            particle_local_ids=np.asarray(
                particle_local_ids.get(queue), dtype=np.int32
            ),
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=starts,
            neighbor_source_boxes_lists=lists,
            root_extent=root_extent,
            table_root_extent=root_extent * (0.5**min_src_lev),
            table_starting_level=min_src_lev,
            case_encoding_bias=float(case_encoding_bias),
            scaling_power=0,
            has_log_disp=False,
            per_level_tables=True,
            potential_kind=self.potential_kind,
        )
        if list1_plan is None:
            raise ValueError(
                "FusedPointQuadList1Correction requires every non-empty leaf box "
                f"to hold exactly {self.n_q} quadrature nodes"
            )
        self.list1_plan = list1_plan

        # Exact tree-order quadrature weights derived from box extents & table0.q_points
        n_pts = int(tree.nsources)
        q_w_tree = np.zeros(n_pts, dtype=np.float64)
        box_gidx = np.asarray(list1_plan.box_gather_idx_dev.get(queue), dtype=np.int64)
        min_pid_to_active = {
            int(np.min(box_gidx[i])): i for i in range(list1_plan.n_active_boxes)
        }
        box_source_starts = _to_host_array(tree.box_source_starts, queue).astype(np.int64)
        for bid in range(len(raw_counts)):
            if int(raw_counts[bid]) == self.n_q:
                ai = min_pid_to_active.get(int(box_source_starts[bid]), -1)
                if ai >= 0:
                    b_l = root_extent * (0.5 ** int(box_levels[bid]))
                    q_w_tree[box_gidx[ai]] = (b_l**dim) * w_tbl_unit
        self.q_weights_tree = q_w_tree

    def accumulate(
        self,
        density_tree_dev: cla.Array,
        out_pot_dev: cla.Array,
        *,
        queue: cl.CommandQueue | None = None,
        transform: str | None = None,
    ) -> cl.Event:
        """Accumulate the fused ``(M_vol - M_pt_quad) @ density`` correction into *out_pot_dev*."""
        q = self.queue if queue is None else queue
        tf = self.transform if transform is None else transform
        _, evt = execute_list1_loopy(
            wrangler=self,
            queue=q,
            orbit_data=self.orbit_data,
            orbit_dev=self.orbit_dev,
            plan=self.list1_plan,
            mode_coefs=density_tree_dev.reshape(int(density_tree_dev.size)),
            out_pot=out_pot_dev.reshape(int(out_pot_dev.size)),
            transform=tf,
            accumulate=True,
        )
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return evt


def _supports_nd_kwarg(fn: Callable[..., Any]) -> bool:
    """Return True if *fn* accepts a keyword argument ``nd`` (or ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "nd":
            return True
    return False


def make_bhfmm2d_scalar_adapter(
    bhfmm2d_fn: Callable[..., Any],
) -> Callable[..., np.ndarray]:
    """Wrap an upstream ``fmm2dpy.bhfmm2d`` callable as a scalar 2D Biharmonic backend.

    Upstream ``fmm2dpy.bhfmm2d`` evaluates the 2-channel complex Goursat sum

    .. math::

        v(z_i) = \\sum_{j \\neq i} \\left[
            2 c_{j,1} \\ln |z_i - z_j|
            + c_{j,2} \\frac{z_i - z_j}{\\overline{z_i - z_j}}
        \\right]

    with ``charges`` of shape ``(2, N)`` (``nd=1``) or ``(nd, 2, N)``
    (``nd > 1``), complex128.  Setting channel 1 (``c2``) to zero and expanding

    .. math::

        |\\mathbf{x}_i - \\mathbf{x}_j|^2
        = |\\tilde{\\mathbf{x}}_i|^2
          - 2 (\\tilde{x}_i \\tilde{x}_j + \\tilde{y}_i \\tilde{y}_j)
          + |\\tilde{\\mathbf{x}}_j|^2

    about the bounding-box center
    :math:`\\tilde{\\mathbf{x}}_j = \\mathbf{x}_j - \\mathbf{c}` packs all four
    real logarithmic sums into two complex densities:

    * density 0: :math:`c_{0,1,j} = q_j + i q_j |\\tilde{\\mathbf{x}}_j|^2`,
      :math:`c_{0,2,j} = 0`
    * density 1: :math:`c_{1,1,j} = q_j \\tilde{x}_j + i q_j \\tilde{y}_j`,
      :math:`c_{1,2,j} = 0`

    recombining the real and imaginary parts of ``out.pot`` into the exact
    punctured scalar sum
    :math:`\\sum_{j \\neq i} q_j |\\mathbf{x}_i - \\mathbf{x}_j|^2 \\ln |\\mathbf{x}_i - \\mathbf{x}_j|`.
    When *bhfmm2d_fn* accepts ``nd=2``, both densities are evaluated in a
    single tree traversal; otherwise two ``(2, N)`` ``nd=1`` calls are issued.

    Requires Flatiron's two-channel ``(2, N)`` / ``(nd, 2, N)`` ``bhfmm2d``
    source API (``flatironinstitute/fmm2d``). Legacy ``fmm2dpy 0.0.5`` wheels
    expect single-channel ``(nd, N)`` conjugate-coupled charges and are
    rejected with a clear :class:`NotImplementedError`.
    """
    use_nd2 = _supports_nd_kwarg(bhfmm2d_fn)
    legacy_msg = (
        "make_bhfmm2d_scalar_adapter requires Flatiron fmm2d's two-channel "
        "(2, N) / (nd, 2, N) bhfmm2d source API (flatironinstitute/fmm2d). "
        "The legacy fmm2dpy 0.0.5 wheel expects single-channel (nd, N) "
        "conjugate-coupled charges and is not supported by this adapter; "
        "install fmm2dpy from source or pass an explicit scalar backend= callable."
    )

    def _scalar_biharmonic_backend(
        *,
        eps: float,
        sources: np.ndarray,
        charges: np.ndarray,
        pg: int = 1,
    ) -> np.ndarray:
        src_f = np.asfortranarray(sources, dtype=np.float64)
        if src_f.ndim != 2 or src_f.shape[0] != 2:
            raise ValueError(
                f"bhfmm2d adapter expects sources of shape (2, N), got {src_f.shape}"
            )
        n = int(src_f.shape[1])
        q = np.asarray(charges, dtype=np.float64)
        if q.shape != (n,):
            raise ValueError(
                f"bhfmm2d adapter expects 1D scalar charges of shape ({n},), got {q.shape}"
            )
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        # Center coordinates about bounding-box midpoint to preserve translation
        # invariance and avoid floating-point cancellation on shifted domains.
        x = src_f[0]
        y = src_f[1]
        cx = 0.5 * (float(np.min(x)) + float(np.max(x)))
        cy = 0.5 * (float(np.min(y)) + float(np.max(y)))
        xs = x - cx
        ys = y - cy
        r2 = xs * xs + ys * ys

        bh_charges = np.zeros((2, 2, n), dtype=np.complex128, order="F")
        bh_charges[0, 0, :] = q + 1j * (q * r2)
        bh_charges[1, 0, :] = (q * xs) + 1j * (q * ys)

        if use_nd2:
            try:
                res = bhfmm2d_fn(
                    eps=eps,
                    sources=src_f,
                    charges=bh_charges,
                    pg=pg,
                    nd=2,
                )
            except AssertionError as exc:
                raise NotImplementedError(legacy_msg) from exc
            pot = _extract_pot_array(res)
            if pot.shape != (2, n):
                raise ValueError(
                    f"bhfmm2d(nd=2) returned pot with shape {pot.shape}, "
                    f"expected {(2, n)}"
                )
            v0 = np.asarray(pot[0], dtype=np.complex128)
            v1 = np.asarray(pot[1], dtype=np.complex128)
        else:
            try:
                res0 = bhfmm2d_fn(
                    eps=eps,
                    sources=src_f,
                    charges=np.asfortranarray(bh_charges[0], dtype=np.complex128),
                    pg=pg,
                )
                res1 = bhfmm2d_fn(
                    eps=eps,
                    sources=src_f,
                    charges=np.asfortranarray(bh_charges[1], dtype=np.complex128),
                    pg=pg,
                )
            except AssertionError as exc:
                raise NotImplementedError(legacy_msg) from exc
            pot0 = _extract_pot_array(res0)
            if pot0.ndim == 2 and pot0.shape[0] == 1:
                pot0 = pot0[0]
            if pot0.shape != (n,):
                raise ValueError(
                    f"bhfmm2d(nd=1) returned pot with shape {pot0.shape}, "
                    f"expected {(n,)}"
                )
            pot1 = _extract_pot_array(res1)
            if pot1.ndim == 2 and pot1.shape[0] == 1:
                pot1 = pot1[0]
            if pot1.shape != (n,):
                raise ValueError(
                    f"bhfmm2d(nd=1) returned pot with shape {pot1.shape}, "
                    f"expected {(n,)}"
                )
            v0 = np.asarray(pot0, dtype=np.complex128)
            v1 = np.asarray(pot1, dtype=np.complex128)

        # Upstream bhfmm2d evaluates 2 * c1 * log|z_i - z_j|; multiplying by 0.5
        # recovers sum_{j != i} q_j |x_i - x_j|^2 log|x_i - x_j|.
        return 0.5 * (
            r2 * v0.real
            - 2.0 * (xs * v1.real + ys * v1.imag)
            + v0.imag
        )

    return _scalar_biharmonic_backend


def _load_flatiron_routine(kernel_name: str, dim: int) -> Callable[..., Any]:
    """Import and return the Flatiron ``fmm2dpy``/``fmm3dpy`` routine for *(kernel_name, dim)*."""
    pkg_name, fn_names = _SUPPORTED_FLATIRON_KERNELS[(kernel_name, dim)]
    try:
        mod = __import__(pkg_name)
    except ImportError as exc:
        raise ImportError(
            f"FlatironFMMVolumeSolver for {dim}D {kernel_name} requires the "
            f"optional package {pkg_name!r}. Install it with "
            f"`pip install {pkg_name}` (or pass a custom `backend` callable)."
        ) from exc

    for fn_name in fn_names:
        fn = getattr(mod, fn_name, None)
        if fn is not None:
            if kernel_name == "biharmonic" and dim == 2:
                return make_bhfmm2d_scalar_adapter(fn)
            return fn
    raise ImportError(
        f"Package {pkg_name!r} does not expose any of {fn_names!r} required "
        f"for {dim}D {kernel_name}. Install a version of {pkg_name!r} exposing "
        f"{fn_names[0]!r} or pass a custom `backend` callable."
    )


def _normalize_stokes_tables(
    dim: int,
    near_field_table: Any,
    *,
    mu: float = 1.0,
) -> dict[tuple[int, int], list[NearFieldInteractionTable]]:
    """Normalize Stokes component tables into a full ``(i, j) -> list[table]`` mapping."""
    from sumpy.kernel import StokesletKernel

    out: dict[tuple[int, int], list[NearFieldInteractionTable]] = {}
    if isinstance(near_field_table, Mapping):
        for i in range(dim):
            for j in range(dim):
                if (i, j) in near_field_table:
                    raw = near_field_table[(i, j)]
                elif (j, i) in near_field_table:
                    raw = near_field_table[(j, i)]
                else:
                    candidates = [
                        repr(StokesletKernel(dim, i, j)),
                        repr(StokesletKernel(dim, j, i)),
                    ]
                    try:
                        from volumential import free_space_kernels as op

                        candidates.extend([
                            repr(op.stokes_velocity(dim, i, j, mu=mu)),
                            repr(op.stokes_velocity(dim, j, i, mu=mu)),
                        ])
                    except (ImportError, AttributeError):
                        pass
                    matched = None
                    for key in candidates:
                        if key in near_field_table:
                            matched = near_field_table[key]
                            break
                    if matched is None:
                        raise KeyError(
                            f"Missing Stokes near-field table for component {(i, j)}"
                        )
                    raw = matched
                out[(i, j)] = _normalize_table_list(raw)
        return out

    if isinstance(near_field_table, Sequence) and len(near_field_table) == dim:
        for i in range(dim):
            row = near_field_table[i]
            if not isinstance(row, Sequence) or len(row) != dim:
                raise ValueError(
                    f"Stokes near_field_table sequence must have shape ({dim}, {dim})"
                )
            for j in range(dim):
                out[(i, j)] = _normalize_table_list(row[j])
        return out

    raise TypeError(
        "Stokes near_field_table must be a mapping keyed by (i, j) (or kernel repr) "
        f"or a ({dim}, {dim}) nested sequence of NearFieldInteractionTable objects"
    )


def _infer_stokes_sign(
    dim: int,
    table00: NearFieldInteractionTable,
    *,
    mu: float,
    stokes_sign: float | str,
) -> float:
    """Infer Stokeslet sign convention (+1 physical vs -1 Sumpy) from *table00*."""
    if isinstance(stokes_sign, (int, float, np.integer, np.floating)):
        sgn = float(stokes_sign)
        if sgn not in (-1.0, 1.0):
            raise ValueError(f"stokes_sign must be +1, -1, or 'auto'; got {stokes_sign!r}")
        return sgn
    if stokes_sign != "auto":
        raise ValueError(f"stokes_sign must be +1, -1, or 'auto'; got {stokes_sign!r}")

    kfunc = getattr(table00, "kernel_func", None)
    if kfunc is None:
        raise ValueError(
            "Cannot automatically infer stokes_sign because near_field_table[(0, 0)] "
            "has no kernel_func; pass stokes_sign=+1 or stokes_sign=-1 explicitly."
        )
    probe = (2.0, 0.0) if dim == 2 else (2.0, 0.0, 0.0)
    val = float(np.real(kfunc(*probe)))
    ref_pos = float(
        _eval_stokes_component_green(
            dim, 0, 0, np.array(probe, dtype=np.float64)[:, None], mu=mu, sign=1.0
        )[0]
    )
    if abs(val + ref_pos) < 1e-6 * abs(ref_pos):
        return -1.0
    if abs(val - ref_pos) < 1e-6 * abs(ref_pos):
        return 1.0
    raise ValueError(
        f"Cannot automatically infer stokes_sign: table kernel_func{probe}={val!r} "
        f"matches neither +{ref_pos!r} nor -{ref_pos!r} for mu={mu}; "
        "check mu or pass stokes_sign=+1 or stokes_sign=-1 explicitly."
    )


class FlatironFMMVolumeSolver:
    """Volume-potential solver bridging Flatiron ``fmm2dpy``/``fmm3dpy`` with
    Volumential's fused Loopy canonical-orbit List 1 tables.

    Evaluates the punctured point-quadrature potential through Flatiron's FMM
    (or an injected *backend* callable) and corrects all List 1 interactions to
    Volumential's singular volume quadrature in a single device-resident Loopy
    pass.

    Parameters
    ----------
    queue:
        PyOpenCL command queue.
    tree:
        Device :class:`boxtree.Tree` with ``sources_are_targets=True``.
    trav:
        :class:`boxtree.traversal.FMMTraversalInfo` for *tree*.
    kernel:
        Kernel name (``"laplace"``, ``"helmholtz"``, ``"stokes"``,
        ``"biharmonic"``) or matching :mod:`sumpy.kernel` object.
    near_field_table:
        Built :class:`~volumential.nearfield_potential_table.NearFieldInteractionTable`
        (or per-level sequence) for scalar kernels, or a ``(i, j)`` mapping /
        ``(dim, dim)`` matrix of tables for Stokes.
    dim:
        Spatial dimension (2 or 3); inferred from *tree* when omitted.
    eps:
        Requested FMM accuracy passed to ``fmm2dpy``/``fmm3dpy``.
    helmholtz_k:
        Wave number :math:`k` (required for Helmholtz kernels).
    mu:
        Dynamic viscosity :math:`\\mu` (for Stokes kernels, default ``1.0``).
    stokes_sign:
        Stokeslet sign convention: ``"auto"`` (default, inferred from the
        ``(0, 0)`` table's ``kernel_func``), ``+1.0`` (physical
        :math:`-\\mu\\Delta u + \\nabla p = f`), or ``-1.0`` (Sumpy
        ``StokesletKernel`` sign).
    backend:
        Optional callable overriding the default ``fmm2dpy``/``fmm3dpy`` routine.
        Called with Flatiron-style keyword arguments (``eps``, ``sources``,
        ``charges``/``stoklet``, ``pg=1``/``ifppreg=1``, plus ``zk`` for
        Helmholtz) and expected to return either an object with a ``.pot``
        attribute or a NumPy array directly.
    backend_scale:
        Multiplicative normalization mapping *backend*'s output to Volumential's
        physical Green's function.  ``"auto"`` (default) calibrates the factor
        via a probe at setup time (and verifies consistency across two distinct
        orthogonal displacements for 2D biharmonic to confirm pure
        :math:`r^2 \\ln r` scaling).
    quad_order:
        Optional quadrature order per axis; inferred from *near_field_table*.
    potential_kind:
        ``1`` (default) for standard volume potentials or ``2`` for exterior-
        normalized potentials.
    transform:
        Loopy transform kind (``"auto"``, ``"cpu"``, or ``"gpu"``).
    case_encoding_bias:
        Rounding bias matching Volumential's List 1 case encoder.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        kernel: Any,
        near_field_table: Any,
        *,
        dim: int | None = None,
        eps: float = 1e-12,
        helmholtz_k: float | complex | None = None,
        mu: float = 1.0,
        stokes_sign: float | str = "auto",
        backend: Callable[..., Any] | None = None,
        backend_scale: float | complex | str = "auto",
        quad_order: int | None = None,
        potential_kind: int = 1,
        transform: str = "auto",
        case_encoding_bias: float = 1e-4,
    ) -> None:
        inferred_dim = int(tree.dimensions) if dim is None else int(dim)
        kernel_name, k_dim = _normalize_kernel_name(kernel, inferred_dim)
        if k_dim != int(tree.dimensions):
            raise ValueError(
                f"kernel dim ({k_dim}) != tree.dimensions ({tree.dimensions})"
            )
        if (kernel_name, k_dim) not in _SUPPORTED_FLATIRON_KERNELS:
            raise ValueError(
                f"Unsupported Flatiron FMM combination (kernel={kernel_name!r}, dim={k_dim}). "
                f"Supported pairs: {sorted(_SUPPORTED_FLATIRON_KERNELS)}"
            )
        if not getattr(tree, "sources_are_targets", False):
            raise ValueError(
                "FlatironFMMVolumeSolver requires a coincident tree (sources_are_targets=True)"
            )
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {eps!r}")

        if kernel_name == "helmholtz":
            if helmholtz_k is None or complex(helmholtz_k) == 0.0:
                raise ValueError(
                    "helmholtz_k must be specified and nonzero for Helmholtz kernels"
                )
            k_val: float | complex | None = complex(helmholtz_k)
        else:
            k_val = None

        if kernel_name == "stokes":
            mu_val = float(mu)
            if not math.isfinite(mu_val) or mu_val <= 0.0:
                raise ValueError(f"mu must be finite and positive, got {mu!r}")
        else:
            mu_val = float(mu)

        self.queue = queue
        self.tree = tree
        self.trav = trav
        self.dim = k_dim
        self.kernel_name = kernel_name
        self.eps = float(eps)
        self.helmholtz_k = k_val
        self.mu = mu_val
        self.is_vector = kernel_name == "stokes"
        self.is_complex = kernel_name == "helmholtz"
        self.eval_dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.n_pts = int(tree.nsources)
        self.transform = transform

        if backend is not None:
            self._backend = backend
        else:
            self._backend = _load_flatiron_routine(kernel_name, k_dim)

        # Extract tree-order coordinates and user<->tree permutations once
        self.sources_tree = np.asfortranarray(
            np.stack(
                [_to_host_array(tree.sources[a], queue).astype(np.float64) for a in range(k_dim)],
                axis=0,
            )
        )
        if getattr(tree, "user_source_ids", None) is not None:
            self.user_source_ids = _to_host_array(tree.user_source_ids, queue).astype(
                np.int64
            )
        else:
            self.user_source_ids = np.arange(self.n_pts, dtype=np.int64)
        if getattr(tree, "sorted_target_ids", None) is not None:
            self.sorted_target_ids = _to_host_array(
                tree.sorted_target_ids, queue
            ).astype(np.int64)
        else:
            inv = np.empty(self.n_pts, dtype=np.int64)
            inv[self.user_source_ids] = np.arange(self.n_pts, dtype=np.int64)
            self.sorted_target_ids = inv

        # Build fused (M_vol - M_pt_quad) canonical-orbit Loopy List 1 corrector(s)
        self._scalar_corr: FusedPointQuadList1Correction | None = None
        self._stokes_corrs: dict[tuple[int, int], FusedPointQuadList1Correction] = {}
        self.stokes_sign = 1.0

        if not self.is_vector:
            scalar_tables = _normalize_table_list(near_field_table)
            _validate_scalar_table_provenance(
                scalar_tables,
                kernel_name,
                is_complex=self.is_complex,
                helmholtz_k=self.helmholtz_k,
            )
            if kernel_name == "laplace":
                scale_rule = "log_const" if k_dim == 2 else "homogeneous"
                scaling_power = 2.0
                log_coeff = (-0.5 / math.pi) if k_dim == 2 else 0.0
            elif kernel_name == "biharmonic":
                scale_rule = "biharmonic_2d"
                scaling_power = 4.0
                log_coeff = 0.0
            else:
                scale_rule = "none"
                scaling_power = 0.0
                log_coeff = 0.0

            self._scalar_corr = FusedPointQuadList1Correction(
                queue,
                tree,
                trav,
                scalar_tables,
                lambda dx: _eval_scalar_green(
                    kernel_name, k_dim, dx, helmholtz_k=self.helmholtz_k
                ),
                eval_dtype=self.eval_dtype,
                scale_rule=scale_rule,
                scaling_power=scaling_power,
                log_coeff=log_coeff,
                quad_order=quad_order,
                potential_kind=potential_kind,
                transform=transform,
                case_encoding_bias=case_encoding_bias,
            )
            self.quad_order = self._scalar_corr.quad_order
            self.q_weights_tree = self._scalar_corr.q_weights_tree
        else:
            stokes_tables = _normalize_stokes_tables(k_dim, near_field_table, mu=mu_val)
            self.stokes_sign = _infer_stokes_sign(
                k_dim, stokes_tables[(0, 0)][0], mu=mu_val, stokes_sign=stokes_sign
            )
            _validate_stokes_table_provenance(
                stokes_tables, k_dim, mu=mu_val, stokes_sign=self.stokes_sign
            )
            for i in range(k_dim):
                for j in range(k_dim):
                    if k_dim == 2 and i == j:
                        s_rule = "log_const"
                        s_log = -self.stokes_sign / (4.0 * math.pi * mu_val)
                    else:
                        s_rule = "homogeneous"
                        s_log = 0.0
                    self._stokes_corrs[(i, j)] = FusedPointQuadList1Correction(
                        queue,
                        tree,
                        trav,
                        stokes_tables[(i, j)],
                        lambda dx, _i=i, _j=j: _eval_stokes_component_green(
                            k_dim, _i, _j, dx, mu=mu_val, sign=self.stokes_sign
                        ),
                        eval_dtype=self.eval_dtype,
                        scale_rule=s_rule,
                        scaling_power=2.0,
                        log_coeff=s_log,
                        quad_order=quad_order,
                        potential_kind=potential_kind,
                        transform=transform,
                        case_encoding_bias=case_encoding_bias,
                    )
            self.quad_order = self._stokes_corrs[(0, 0)].quad_order
            self.q_weights_tree = self._stokes_corrs[(0, 0)].q_weights_tree

        # Calibrate or set multiplicative backend normalization scale
        if backend_scale == "auto":
            self.backend_scale = self._calibrate_backend_scale()
        elif isinstance(backend_scale, (int, float, complex, np.number)):
            self.backend_scale = (
                complex(backend_scale) if self.is_complex else float(backend_scale)
            )
        else:
            raise ValueError(
                f"backend_scale must be 'auto' or a numeric scalar, got {backend_scale!r}"
            )

    def _call_backend(
        self, sources: np.ndarray, weighted_strengths: np.ndarray
    ) -> np.ndarray:
        """Invoke the Flatiron FMM backend on tree-order *sources* and *weighted_strengths*."""
        src_f = np.asfortranarray(sources, dtype=np.float64)
        if self.kernel_name == "helmholtz":
            res = self._backend(
                eps=self.eps,
                zk=self.helmholtz_k,
                sources=src_f,
                charges=np.ascontiguousarray(weighted_strengths, dtype=np.complex128),
                pg=1,
            )
            return _extract_pot_array(res).astype(np.complex128, copy=False)

        if self.kernel_name == "stokes":
            stok = np.asfortranarray(weighted_strengths, dtype=np.float64)
            try:
                res = self._backend(
                    eps=self.eps,
                    sources=src_f,
                    stoklet=stok,
                    ifppreg=1,
                )
            except TypeError:
                res = self._backend(
                    eps=self.eps,
                    sources=src_f,
                    stoklet=stok,
                    pg=1,
                )
            pot = _extract_pot_array(res)
            if pot.ndim == 3 and pot.shape[0] == 1:
                pot = pot[0]
            if pot.shape != (self.dim, src_f.shape[1]):
                raise ValueError(
                    f"Stokes backend returned shape {pot.shape}, "
                    f"expected {(self.dim, src_f.shape[1])}"
                )
            return pot.astype(np.float64, copy=False)

        # Scalar real kernels: 2D/3D Laplace, 2D Biharmonic
        charges = np.ascontiguousarray(weighted_strengths, dtype=np.float64)
        res = self._backend(
            eps=self.eps,
            sources=src_f,
            charges=charges,
            pg=1,
        )
        pot = _extract_pot_array(res)
        if np.iscomplexobj(pot) and not self.is_complex:
            pot = pot.real
        return np.asarray(pot, dtype=np.float64)

    def _calibrate_backend_scale(self) -> float | complex:
        """Measure the exact multiplicative scale mapping backend output to physical G."""
        r_probe = (
            1.0 / max(abs(self.helmholtz_k), 1.0)
            if self.kernel_name == "helmholtz" and self.helmholtz_k is not None
            else 2.0
        )
        pts = np.zeros((self.dim, 2), dtype=np.float64, order="F")
        pts[0, 1] = r_probe
        dx = np.zeros((self.dim, 1), dtype=np.float64)
        dx[0, 0] = r_probe

        if self.is_vector:
            stok = np.zeros((self.dim, 2), dtype=np.float64, order="F")
            stok[0, 0] = 1.0
            out = self._call_backend(pts, stok)
            measured = float(out[0, 1])
            ref = float(
                _eval_stokes_component_green(
                    self.dim, 0, 0, dx, mu=self.mu, sign=self.stokes_sign
                )[0]
            )
            if not math.isfinite(measured) or abs(measured) == 0.0:
                raise RuntimeError(
                    f"Stokes backend probe returned invalid value {measured!r}"
                )
            return ref / measured

        if self.kernel_name == "biharmonic":
            # Multi-displacement probe at r1 = 0.5 (along x) and r2 = 1.5 (along y):
            # distinct radii on opposite sides of r = 1 plus orthogonal directions
            # prove true r^2 log(r) scaling and catch any log(r), constant, r^2,
            # or anisotropic channel contamination.
            pts_bh = np.array(
                [[0.0, 0.5, 0.0], [0.0, 0.0, 1.5]],
                dtype=np.float64,
                order="F",
            )
            charges_bh = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            out_bh = self._call_backend(pts_bh, charges_bh)
            dx_bh = pts_bh[:, 1:]
            ref_bh = _eval_scalar_green("biharmonic", 2, dx_bh)
            scales: list[float] = []
            for idx, r_val in enumerate((0.5, 1.5)):
                m_val = float(out_bh[idx + 1])
                if not math.isfinite(m_val) or abs(m_val) == 0.0:
                    raise RuntimeError(
                        f"Backend probe for 2D biharmonic at r={r_val} "
                        f"returned invalid value {m_val!r}"
                    )
                scales.append(float(ref_bh[idx]) / m_val)
            rel_diff = abs(scales[0] - scales[1]) / max(
                abs(scales[0]), abs(scales[1])
            )
            tol = min(1e-2, max(1e-8, 1e2 * self.eps))
            if rel_diff > tol:
                raise ValueError(
                    "2D biharmonic backend failed multi-displacement Green's "
                    f"function calibration: scale(r=0.5)={scales[0]:.12g} vs "
                    f"scale(r=1.5)={scales[1]:.12g} "
                    f"(rel_diff={rel_diff:.3e} > {tol:.1e}). "
                    "Expected scalar kernel proportional to r^2 log(r) without "
                    "spurious log(r), constant, or anisotropic channel terms."
                )
            return 0.5 * (scales[0] + scales[1])

        charges = np.array([1.0, 0.0], dtype=self.eval_dtype)
        out = self._call_backend(pts, charges)
        measured_val = complex(out[1]) if self.is_complex else float(out[1])
        ref_val = _eval_scalar_green(
            self.kernel_name, self.dim, dx, helmholtz_k=self.helmholtz_k
        )[0]
        if not np.isfinite(measured_val) or abs(measured_val) == 0.0:
            raise RuntimeError(
                f"Backend probe for {self.dim}D {self.kernel_name} returned invalid value {measured_val!r}"
            )
        ratio = ref_val / measured_val
        return complex(ratio) if self.is_complex else float(np.real(ratio))

    def evaluate(
        self,
        density: np.ndarray | cla.Array,
        weights: np.ndarray | cla.Array | None = None,
        *,
        in_tree_order: bool = False,
        return_device: bool = False,
    ) -> np.ndarray | cla.Array:
        """Evaluate the volume potential for *density* on the boxtree quadrature nodes.

        Parameters
        ----------
        density:
            Source density ``(n_pts,)`` for scalar kernels or ``(dim, n_pts)``
            for Stokes, in user order (unless ``in_tree_order=True``).
        weights:
            Optional quadrature weights ``(n_pts,)``.  When omitted, exact
            tensor-product Gauss--Legendre leaf weights are used.
        in_tree_order:
            If ``True``, *density*, *weights*, and the returned potential use
            boxtree order directly.
        return_device:
            If ``True``, return a :class:`pyopencl.array.Array` on ``self.queue``
            (only valid when ``in_tree_order=True`` or after reordering).
        """
        queue = self.queue
        f_host = _to_host_array(density, queue).astype(self.eval_dtype, copy=False)

        if self.is_vector:
            if f_host.shape != (self.dim, self.n_pts):
                raise ValueError(
                    f"Stokes density must have shape {(self.dim, self.n_pts)}, got {f_host.shape}"
                )
            f_tree = f_host if in_tree_order else f_host[:, self.user_source_ids]
        else:
            if f_host.shape != (self.n_pts,):
                raise ValueError(
                    f"Scalar density must have shape {(self.n_pts,)}, got {f_host.shape}"
                )
            f_tree = f_host if in_tree_order else f_host[self.user_source_ids]

        if weights is None:
            w_tree = self.q_weights_tree
        else:
            w_host = _to_host_array(weights, queue).astype(np.float64, copy=False)
            if w_host.shape != (self.n_pts,):
                raise ValueError(
                    f"weights must have shape {(self.n_pts,)}, got {w_host.shape}"
                )
            w_tree = w_host if in_tree_order else w_host[self.user_source_ids]
            if not np.allclose(w_tree, self.q_weights_tree, rtol=1e-12, atol=1e-13):
                raise ValueError(
                    "Explicit weights must match the canonical leaf Gauss-Legendre "
                    "quadrature weights used by FusedPointQuadList1Correction "
                    "(within rtol=1e-12, atol=1e-13)."
                )

        # 1. Global punctured point-quadrature potential via Flatiron FMM
        weighted_f = f_tree * (w_tree[None, :] if self.is_vector else w_tree)
        u_pt = self.backend_scale * self._call_backend(self.sources_tree, weighted_f)

        # 2. Single fused (M_vol - M_pt_quad) Loopy canonical-orbit List 1 pass
        if not self.is_vector:
            assert self._scalar_corr is not None
            out_dev = cla.to_device(
                queue, np.ascontiguousarray(u_pt, dtype=self.eval_dtype)
            )
            f_dev = cla.to_device(
                queue, np.ascontiguousarray(f_tree, dtype=self.eval_dtype)
            )
            evt = self._scalar_corr.accumulate(f_dev, out_dev, queue=queue)
            evt.wait()
            if in_tree_order and return_device:
                return out_dev
            out_tree = out_dev.get(queue)
            out_final = out_tree if in_tree_order else out_tree[self.sorted_target_ids]
            return cla.to_device(queue, np.ascontiguousarray(out_final)) if return_device else out_final

        out_comps_dev = [
            cla.to_device(queue, np.ascontiguousarray(u_pt[i], dtype=self.eval_dtype))
            for i in range(self.dim)
        ]
        f_comps_dev = [
            cla.to_device(queue, np.ascontiguousarray(f_tree[j], dtype=self.eval_dtype))
            for j in range(self.dim)
        ]
        events: list[cl.Event] = []
        for i in range(self.dim):
            for j in range(self.dim):
                events.append(
                    self._stokes_corrs[(i, j)].accumulate(
                        f_comps_dev[j], out_comps_dev[i], queue=queue
                    )
                )
        for evt in events:
            evt.wait()
        out_tree = np.stack([c.get(queue) for c in out_comps_dev], axis=0)
        out_final = out_tree if in_tree_order else out_tree[:, self.sorted_target_ids]
        return cla.to_device(queue, np.ascontiguousarray(out_final)) if return_device else out_final


def make_flatiron_fmm_solver(
    queue: cl.CommandQueue,
    tree: Any,
    trav: Any,
    kernel: Any,
    near_field_table: Any,
    **kwargs: Any,
) -> FlatironFMMVolumeSolver:
    """Factory constructing a configured :class:`FlatironFMMVolumeSolver`."""
    return FlatironFMMVolumeSolver(
        queue,
        tree,
        trav,
        kernel,
        near_field_table,
        **kwargs,
    )


def make_finufft_smooth_backend(
    dim: int,
    spectral_symbol: Callable[[np.ndarray], np.ndarray],
    *,
    n_modes: int | tuple[int, ...],
    domain_extent: float,
    domain_origin: Sequence[float] | None = None,
    eps: float = 1e-12,
    finufft_module: Any = None,
) -> Callable[..., np.ndarray]:
    """Build a standalone ``finufft`` type-1/type-2 periodic spectral convolution hook.

    Returns a callable that evaluates a smooth periodic Fourier-space
    convolution on arbitrary non-uniform volume nodes using ``finufft``'s
    :math:`O(N + M \\log M)` NUFFT transforms.  Note that this evaluates a
    periodic spectral convolution and is intended as a standalone smooth-part
    building block rather than a drop-in free-space
    :class:`FlatironFMMVolumeSolver` backend.
    """
    if dim not in (2, 3):
        raise ValueError(f"finufft smooth backend requires dim in (2, 3), got {dim}")
    if domain_extent <= 0.0:
        raise ValueError(f"domain_extent must be positive, got {domain_extent!r}")

    if finufft_module is None:
        try:
            import finufft as finufft_module  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "make_finufft_smooth_backend requires the optional package 'finufft'. "
                "Install it with `pip install finufft`."
            ) from exc

    mode_tuple = (
        (int(n_modes),) * dim
        if isinstance(n_modes, (int, np.integer))
        else tuple(int(m) for m in n_modes)
    )
    if len(mode_tuple) != dim or any(m <= 0 for m in mode_tuple):
        raise ValueError(f"invalid n_modes={n_modes!r} for dim={dim}")

    origin = (
        np.zeros(dim, dtype=np.float64)
        if domain_origin is None
        else np.asarray(domain_origin, dtype=np.float64)
    )
    if origin.shape != (dim,):
        raise ValueError(f"domain_origin must have length {dim}, got {origin.shape}")

    scale_x = 2.0 * math.pi / float(domain_extent)
    # Standard centered FFT integer mode grids matching finufft modeord=0
    k_axes = [
        (np.arange(m, dtype=np.float64) - (m // 2)) * scale_x for m in mode_tuple
    ]
    k_mesh = np.meshgrid(*k_axes, indexing="ij")
    k_vec = np.stack([g.ravel() for g in k_mesh], axis=0)
    hat_vals = np.asarray(spectral_symbol(k_vec), dtype=np.complex128).reshape(mode_tuple)
    norm = 1.0 / (float(domain_extent) ** dim)

    t1_fn = getattr(finufft_module, f"nufft{dim}d1")
    t2_fn = getattr(finufft_module, f"nufft{dim}d2")

    def _backend(
        *,
        eps: float = eps,
        sources: np.ndarray,
        charges: np.ndarray,
        pg: int = 1,
        **_extra: Any,
    ) -> np.ndarray:
        _ = pg
        coords = [
            np.ascontiguousarray((sources[a] - origin[a]) * scale_x, dtype=np.float64)
            for a in range(dim)
        ]
        c_in = np.ascontiguousarray(charges, dtype=np.complex128)
        f_hat = t1_fn(*coords, c_in, mode_tuple, isign=-1, eps=float(eps))
        u_vals = t2_fn(*coords, f_hat * hat_vals * norm, isign=+1, eps=float(eps))
        return np.asarray(u_vals)

    return _backend


__all__ = [
    "FlatironFMMVolumeSolver",
    "FusedPointQuadList1Correction",
    "make_bhfmm2d_scalar_adapter",
    "make_finufft_smooth_backend",
    "make_flatiron_fmm_solver",
]
