# SPDX-License-Identifier: MIT
"""Single-``cc`` Loopty ``StageBundle`` builder and runtime facade for OMG-BIE."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle, StageSpec
from loopty.runtime import set_num_threads as _loopty_set_num_threads

from volumential.fmm._bie_common.dispatch import (
    as_f64,
    as_rc,
    thread_scope,
)
from volumential.fmm._omg_bie_kernels import (
    _lir_eval as _le,
    _lir_proj_linalg as _lp,
)
from volumential.fmm._omg_bie_kernels._special_sub import OMG_BESSEL_K_TABLE


EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {}
_OMG_EXT_C_SOURCE: str = ""
_ZERO_AINV_9 = np.zeros(9, dtype=np.float64)
_CHUNK_PAIRS, _CHUNK_SCALAR, _SMALL_K, _SMALL_RAS = 64, 256, 24, 12
_OMG_EXTRA_FLAGS: tuple[str, ...] = (
    "-funroll-loops", "-fno-math-errno", "-fno-trapping-math",
)


def _omg_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return an empty tuple; zero external C99 helpers remain in OMG-BIE."""
    return ()


# (kernel, is_poly_dtype, has_is_c_const, parallel_loop_var, waive_reason)
_LIR_SPECS: dict[str, tuple[Any, bool, bool, str | None, str]] = {
    "csr_gs_sweep": (_le.mg_csr_gs_sweep_lir_kernel, True, False, None, ""),
    "leaf_block_jacobi": (
        _le.mg_apply_leaf_block_jacobi_lir_kernel, True, False, "b",
        "disjoint leaf ranges",
    ),
    "leaf_ras": (
        _le.mg_apply_leaf_ras_lir_kernel, True, False, "b", "disjoint leaf ranges",
    ),
    "compute_block_norms": (
        _le.mg_compute_block_norms_lir_kernel, True, True, "b",
        "disjoint block workspaces",
    ),
    "eval_tri_near_pairs": (
        _le.mg_eval_tri_near_pairs_lir_kernel, True, True, "p",
        "disjoint pair outputs",
    ),
    "eval_list2_scalar": (
        _le.mg_eval_list2_scalar_lir_kernel, True, True, "loc_p",
        "disjoint pair/mirror slots",
    ),
    "project_leaf_list1": (
        _lp.mg_project_leaf_list1_lir_kernel, True, True, "loc_p",
        "disjoint pair/diag outputs",
    ),
    "batch_invert_blocks": (
        _lp.mg_batch_invert_blocks_lir_kernel, True, True, "loc_b",
        "disjoint block slices",
    ),
    "batch_ras_own_rows": (
        _lp.mg_batch_ras_own_rows_lir_kernel, True, True, "loc_b",
        "disjoint patch slices",
    ),
    "vertex_sheet_block": (
        _le.mg_apply_vertex_sheet_block_lir_kernel, False, False, None, "",
    ),
    "batched_leaf_topo_bfs": (
        _le.mg_batched_leaf_topo_bfs_lir_kernel, False, False, None, "",
    ),
    "extract_leaf_curl_csr": (
        _le.mg_extract_leaf_curl_csr_lir_kernel, False, False, "b",
        "disjoint leaf slices",
    ),
    "leaf_curl_spmm_batched": (
        _le.mg_leaf_curl_spmm_batched_lir_kernel, False, False, "b",
        "disjoint leaf output slices",
    ),
    "eval_maue_pairs": (
        _le.mg_eval_maue_pairs_lir_kernel, False, False, "p",
        "disjoint pair outputs",
    ),
    "eval_vec_tri_near_pairs": (
        _le.mg_eval_vec_tri_near_pairs_lir_kernel, False, False, "p",
        "disjoint pair outputs",
    ),
    "eval_vec_leaf_pairs": (
        _le.mg_eval_vec_leaf_pairs_lir_kernel, False, False, "kp",
        "disjoint pair slices",
    ),
    "eval_list2_vec": (
        _le.mg_eval_list2_vec_lir_kernel, False, False, "loc_p",
        "disjoint pair outputs",
    ),
    "project_vec_leaf_list1": (
        _lp.mg_project_vec_leaf_list1_lir_kernel, False, False, "loc_p",
        "disjoint pair/diag outputs",
    ),
    "project_maue_leaf_list1": (
        _lp.mg_project_maue_leaf_list1_lir_kernel, False, False, "loc_p",
        "disjoint pair/mirror slots",
    ),
    "project_maue_leaf_diag_sparse": (
        _lp.mg_project_maue_leaf_diag_sparse_lir_kernel, False, False, "loc_b",
        "disjoint leaf slices",
    ),
    "batched_bounded_skel_id": (
        _lp.mg_batched_bounded_skel_id_lir_kernel, False, False, "b",
        "disjoint box workspaces",
    ),
}
_OMG_LIR_KERNELS: dict[str, Any] = {k: v[0] for k, v in _LIR_SPECS.items()}


_OPT_FULL_DEFAULTS: dict[str, dict[str, Any]] = {
    "compute_block_norms": {
        "v_offsets": True, "w_offsets": True, "work_v": True, "work_w": True,
    },
    "batched_leaf_topo_bfs": {
        "node_elem": True, "comp_ids": True, "straddling_flags": True,
    },
    "extract_leaf_curl_csr": {
        "out_aq_idx": True, "out_row_counts": True, "out_col_idx": True,
        "out_v0": True, "out_v1": True, "out_v2": True,
    },
    "project_leaf_list1": {
        "d_indptr": True, "d_indices": True, "d_data": True,
        "fine_l1_offsets": True, "fine_l1_out": True,
    },
    "project_vec_leaf_list1": {
        "d_indptr": True, "d_indices": True, "d_data": True,
        "fine_l1_offsets": True, "fine_l1_out": True,
    },
}


def _proj_l1_stage(base: str, ic: bool, use_d: bool, use_f: bool) -> str:
    suf = "" if (use_d and use_f) else f"_d{int(use_d)}f{int(use_f)}"
    return f"{base}{suf}{'_c16' if ic else ''}"


def _bfs_stage(has_e: bool, has_c: bool) -> str:
    return (
        "batched_leaf_topo_bfs"
        if (has_e and has_c)
        else f"batched_leaf_topo_bfs_e{int(has_e)}c{int(has_c)}"
    )


def _iter_omg_stage_specs() -> list[tuple[str, Any, str | None, str]]:
    items: list[tuple[str, Any, str | None, str]] = []
    for name, (base, is_poly, has_isc, lv, reason) in _LIR_SPECS.items():
        variants = (
            (("", np.dtype("<f8"), False), ("_c16", np.dtype("<c16"), True))
            if is_poly else (("", None, False),)
        )
        opt_kw = _OPT_FULL_DEFAULTS.get(name, {})
        for suf, dt, ic in variants:
            sp_kw = {
                **({"T_lir": dt} if dt is not None else {}),
                **({"is_c": ic} if has_isc else {}),
                **opt_kw,
            }
            k = base.specialize(**sp_kw) if sp_kw else base
            items.append((f"{name}{suf}", k, lv, reason))
    for suf, dt, ic in (
        ("", np.dtype("<f8"), False), ("_c16", np.dtype("<c16"), True)
    ):
        kf = _le.mg_compute_block_norms_lir_kernel.specialize(
            T_lir=dt, is_c=ic, v_offsets=None, w_offsets=None,
            work_v=None, work_w=None,
        )
        items.append((
            f"compute_block_norms_frob{suf}", kf, "b", "disjoint block workspaces",
        ))
    kc = _le.mg_extract_leaf_curl_csr_lir_kernel.specialize(
        out_aq_idx=None, out_row_counts=None, out_col_idx=None,
        out_v0=None, out_v1=None, out_v2=None,
    )
    items.append(("extract_leaf_curl_csr_count", kc, "b", "disjoint leaf slices"))
    for use_d, use_f in ((True, False), (False, True), (False, False)):
        opt_p = {
            "d_indptr": True if use_d else None,
            "d_indices": True if use_d else None,
            "d_data": True if use_d else None,
            "fine_l1_offsets": True if use_f else None,
            "fine_l1_out": True if use_f else None,
        }
        for base_nm, base_k, dt, ic in (
            ("project_leaf_list1", _lp.mg_project_leaf_list1_lir_kernel,
             np.dtype("<f8"), False),
            ("project_leaf_list1", _lp.mg_project_leaf_list1_lir_kernel,
             np.dtype("<c16"), True),
            ("project_vec_leaf_list1", _lp.mg_project_vec_leaf_list1_lir_kernel,
             None, False),
        ):
            sp_kw = {
                **({"T_lir": dt, "is_c": ic} if dt is not None else {}),
                **opt_p,
            }
            items.append((
                _proj_l1_stage(base_nm, ic, use_d, use_f),
                base_k.specialize(**sp_kw),
                "loc_p",
                "disjoint pair/diag outputs",
            ))
    for has_e, has_c in ((True, False), (False, True), (False, False)):
        kb = _le.mg_batched_leaf_topo_bfs_lir_kernel.specialize(
            node_elem=True if has_e else None,
            comp_ids=True if has_c else None,
            straddling_flags=True if has_e else None,
        )
        items.append((_bfs_stage(has_e, has_c), kb, None, ""))
    return items


def _build_omg_stage_schedules() -> dict[str, Schedule]:
    return {
        nm: (
            Schedule(k).schedule_dynamic(lv, policy="guided", waive_reason=reason)
            if lv is not None else Schedule(k)
        )
        for nm, k, lv, reason in _iter_omg_stage_specs()
    }


def _ident_sched(k: Any) -> Schedule:
    return Schedule(k)


def _make_omg_main_bundle() -> StageBundle:
    def _sched(lv: str | None, reason: str) -> Any:
        return (
            (lambda k: Schedule(k).schedule_dynamic(
                lv, policy="guided", waive_reason=reason
            ))
            if lv is not None else _ident_sched
        )

    specs = {
        nm: StageSpec(k, schedules={"c": _sched(lv, reason)})
        for nm, k, lv, reason in _iter_omg_stage_specs()
    }
    return StageBundle.from_specs(
        specs, name="volumential_omg_bie_v023", max_cache_entries=4,
    )


_OMG_MAIN_BUNDLE: StageBundle = _make_omg_main_bundle()
_OMG_BFS_BUNDLE: StageBundle = StageBundle.from_specs(
    {"op": StageSpec(_le.mg_batched_leaf_topo_bfs_lir_kernel)},
    name="volumential_omg_bfs_v023",
    max_cache_entries=16,
)


def _for_target_omg(bundle: StageBundle) -> Any | None:
    for omp, nat in ((True, True), (False, True), (False, False)):
        try:
            return bundle.for_target(
                "c", openmp=omp, opt_level=3, native=nat,
                extra_flags=_OMG_EXTRA_FLAGS, cache=True,
            )
        except Exception:
            continue
    return None


def _for_params_omg(bundle: StageBundle, **params: Any) -> Any | None:
    for omp, nat in ((True, True), (False, True), (False, False)):
        try:
            return bundle.for_params(
                target="c",
                compile_options={
                    "openmp": omp, "opt_level": 3, "native": nat,
                    "extra_flags": _OMG_EXTRA_FLAGS, "cache": True,
                },
                **params,
            )
        except Exception:
            continue
    return None


@lru_cache(maxsize=1)
def load_omg_bie_stage_bundle() -> Any | None:
    """Compile (once, 1 ``cc`` call, disk-cached) the OMG ``StageBundle``."""
    return _for_target_omg(_OMG_MAIN_BUNDLE)


def _sn(base: str, ic: bool) -> str:
    return f"{base}_c16" if ic else base


def _sv(v: complex | float, ic: bool) -> complex | float:
    return complex(v) if ic else float(np.real(v))


def _dt(ic: bool) -> np.dtype[Any]:
    return np.dtype(np.complex128 if ic else np.float64)


def ainv9(a_inv: np.ndarray | None) -> np.ndarray:
    """Return a 9-element contiguous ``float64`` anisotropic inverse metric."""
    if a_inv is None or a_inv.size == 0:
        return _ZERO_AINV_9
    af = a_inv.ravel()
    if af.size >= 9:
        return as_f64(af[:9])
    out = np.zeros(9)
    out[: af.size] = af
    return out


def _chunks(costs: np.ndarray, cap: int) -> Iterator[tuple[int, int]]:
    n, b0 = int(costs.size), 0
    while b0 < n:
        b1, acc = b0, 0
        while b1 < n and (b1 == b0 or acc + int(costs[b1]) <= cap):
            acc, b1 = acc + int(costs[b1]), b1 + 1
        yield b0, b1
        b0 = b1


def _ws_offs(sizes: np.ndarray, b0: int, b1: int) -> np.ndarray:
    offs = np.zeros(b1 - b0, np.int64)
    if b1 - b0 > 1:
        np.cumsum(sizes[b0 : b1 - 1], out=offs[1:])
    return offs


def _status_flags(info: np.ndarray, out_3d: np.ndarray) -> np.ndarray:
    return np.where(
        (info == 0) & np.all(np.isfinite(out_3d), axis=(1, 2)), 0, 1,
    ).astype(np.int32)


class OmgBieHelperLibrary:
    """Pure-Loopty ``StageBundle`` + ``loopty.linalg`` facade for OMG-BIE."""

    def __init__(self, bundle: Any) -> None:
        self._bundle = bundle

    @property
    def path(self) -> Path | None:
        """Return shared-library path of the compiled ``StageBundle``."""
        p = getattr(self._bundle, "path", None)
        return Path(p) if p is not None else None

    @property
    def manifest(self) -> Any:
        """Return ``None`` (no external C module; all kernels are Loopty LIR)."""
        return None

    @property
    def stage_bundle(self) -> Any:
        """Return the compiled Loopty ``StageBundle`` handle."""
        return self._bundle

    def mg_set_omp_threads(self, n_threads: int) -> None:
        """Configure OpenMP threads via :func:`loopty.runtime.set_num_threads`."""
        if n_threads > 0:
            _loopty_set_num_threads(int(n_threads))

    def call(
        self, stage: str, *, is_complex: bool = False, n_threads: int = 0,
        **kw: Any,
    ) -> None:
        """Invoke one compiled stage with optional OpenMP thread scope."""
        with thread_scope(int(n_threads)):
            self._bundle[_sn(stage, is_complex)](**kw)

    def run_chunks(
        self, stage: str, n: int, chunk: int, n_threads: int, key: str, *,
        is_complex: bool = False, **kw: Any,
    ) -> None:
        """Run a chunked stage loop over ``0..n`` inside one OpenMP scope."""
        fn = self._bundle[_sn(stage, is_complex)]
        with thread_scope(int(n_threads)):
            for p0 in range(0, n, chunk):
                fn(**{key: p0, "n_chunk": min(chunk, n - p0)}, **kw)

    def topo_bfs(
        self, *, node_elem: np.ndarray | None = None,
        comp_ids: np.ndarray | None = None,
        straddling_flags: np.ndarray | None = None,
        n_threads: int = 0, **kw: Any,
    ) -> None:
        """Run leaf topological BFS via ``Optional[Arr]`` specialization."""
        has_e = node_elem is not None
        has_c = comp_ids is not None
        has_s = straddling_flags is not None
        if has_e == has_s:
            fn = self._bundle[_bfs_stage(has_e, has_c)]
        else:
            compiled = _for_params_omg(
                _OMG_BFS_BUNDLE,
                node_elem=True if has_e else None,
                comp_ids=True if has_c else None,
                straddling_flags=True if has_s else None,
            )
            if compiled is None:
                raise RuntimeError("Failed to compile OMG-BIE topo BFS StageBundle")
            fn = compiled["op"]
        opt_kw = {
            k: v for k, v in (
                ("node_elem", node_elem), ("comp_ids", comp_ids),
                ("straddling_flags", straddling_flags),
            )
            if v is not None
        }
        with thread_scope(int(n_threads)):
            fn(**kw, **opt_kw)

    def norms(
        self, nrows: np.ndarray, ncols: np.ndarray, offsets: np.ndarray,
        data: np.ndarray, mode: int, out: np.ndarray, n_threads: int = 0,
    ) -> None:
        """Compute batched Frobenius (0) or spectral (1) block norms."""
        nb = int(nrows.size)
        if nb <= 0:
            return
        ic = bool(np.iscomplexobj(data))
        if int(mode) == 0:
            self.call(
                "compute_block_norms_frob", is_complex=ic, n_threads=n_threads,
                nrows=nrows, ncols=ncols, offsets=offsets[:nb], data=data,
                norm_mode=0, out_norms=out[:nb],
            )
            return
        dt = _dt(ic)
        vo, wo = np.zeros(nb, np.int64), np.zeros(nb, np.int64)
        nrp, ncp = np.maximum(nrows, 0), np.maximum(ncols, 0)
        if nb > 1:
            np.cumsum(ncp[:-1], out=vo[1:])
            np.cumsum(nrp[:-1], out=wo[1:])
        wv = np.empty(max(1, int(np.sum(ncp))), dt)
        ww = np.empty(max(1, int(np.sum(nrp))), dt)
        self.call(
            "compute_block_norms", is_complex=ic, n_threads=n_threads,
            nrows=nrows, ncols=ncols, offsets=offsets[:nb], data=data,
            norm_mode=int(mode), out_norms=out[:nb], v_offsets=vo, w_offsets=wo,
            work_v=wv, work_w=ww,
        )

    def proj_l1(
        self, *, is_vec: bool, dim: int, family_code: int, param: float = 0.0,
        mu: float = 1.0, nu: float = 0.0, alpha: Any, beta: Any, gamma: Any,
        rank1_alpha: float = 0.0, use_weight_scaling: bool,
        a_inv: np.ndarray | None = None, aniso_pref: float = 0.0,
        list1_tgt: np.ndarray, list1_src: np.ndarray,
        leaf_starts: np.ndarray, leaf_ends: np.ndarray,
        xyz_p: np.ndarray, nrm_p: np.ndarray, w_p: np.ndarray,
        sw_p: np.ndarray, isw_p: np.ndarray, q_flat: np.ndarray,
        q_offsets: np.ndarray, leaf_ranks: np.ndarray,
        d_indptr: np.ndarray | None, d_indices: np.ndarray | None,
        d_data: np.ndarray | None,
        has_delta: bool, diag_offsets: np.ndarray, diag_out: np.ndarray,
        store_fine_l1: bool, fine_l1_offsets: np.ndarray | None,
        fine_l1_out: np.ndarray | None, list1_out: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Project scalar (real/complex) or vector leaf List-1 pairs."""
        npi, rp, d = int(list1_tgt.size), int(list1_out.shape[1]), int(dim)
        if npi <= 0 or rp <= 0:
            return
        ic = (not is_vec) and bool(np.iscomplexobj(list1_out))
        dt, nc = _dt(ic), (d if is_vec else 1)
        mnsd = max(nc, nc * int(np.max(leaf_ends - leaf_starts)))
        ch = min(npi, _CHUNK_PAIRS if is_vec else _CHUNK_SCALAR)
        use_d = bool(
            has_delta and d_indptr is not None and d_indices is not None
            and d_data is not None and d_indices.size > 0 and d_data.size > 0
        )
        use_f = bool(
            store_fine_l1 and fine_l1_offsets is not None
            and fine_l1_out is not None
        )
        opt_kw: dict[str, Any] = {}
        if use_d:
            assert d_indptr is not None and d_indices is not None
            assert d_data is not None
            opt_kw["d_indptr"] = d_indptr
            opt_kw["d_indices"] = d_indices
            opt_kw["d_data"] = as_rc(d_data, ic)
        if use_f:
            assert fine_l1_offsets is not None and fine_l1_out is not None
            opt_kw["fine_l1_offsets"] = fine_l1_offsets
            opt_kw["fine_l1_out"] = fine_l1_out.ravel()
        base_nm = "project_vec_leaf_list1" if is_vec else "project_leaf_list1"
        fn = self._bundle[_proj_l1_stage(base_nm, ic, use_d, use_f)]
        common_kw = {
            "dim": d, "family_code": int(family_code), "param": float(param),
            "mu": float(mu), "nu": float(nu), "alpha": _sv(alpha, ic),
            "beta": _sv(beta, ic), "gamma": _sv(gamma, ic),
            "rank1_alpha": float(rank1_alpha),
            "use_weight_scaling": int(use_weight_scaling),
            "a_inv": ainv9(a_inv), "aniso_pref": float(aniso_pref),
            "k_tbl": OMG_BESSEL_K_TABLE, "has_nrm": 1, "has_diag_out": 1,
            "max_nsd": mnsd, "list1_tgt": list1_tgt, "list1_src": list1_src,
            "leaf_starts": leaf_starts, "leaf_ends": leaf_ends, "xyz_p": xyz_p,
            "nrm_p": nrm_p, "w_p": w_p, "sw_p": sw_p, "isw_p": isw_p,
            "q_flat": q_flat.ravel(), "q_offsets": q_offsets,
            "leaf_ranks": leaf_ranks, "diag_offsets": diag_offsets,
            "diag_out": diag_out.ravel(),
            "mrow_ws": np.empty(ch * nc * mnsd, dt),
            "trow_ws": np.empty(ch * nc * rp, dt),
            "list1_out": list1_out, **opt_kw,
        }
        with thread_scope(int(n_threads)):
            for p0 in range(0, npi, ch):
                fn(pair_start=p0, n_chunk=min(ch, npi - p0), **common_kw)

    def _run_lu_lir(
        self, stage: str, ic: bool, n: int, szv: np.ndarray,
        osv: np.ndarray | None, oev: np.ndarray | None,
        io: np.ndarray, oo: np.ndarray, inm: np.ndarray,
        outa: np.ndarray, flags: np.ndarray, sym: int, nt: int,
        nrp: np.ndarray | None = None,
    ) -> None:
        dt, szp = _dt(ic), np.maximum(szv, 0)
        nnp = szp * szp
        fn = self._bundle[_sn(stage, ic)]
        with thread_scope(int(nt)):
            for b0, b1 in _chunks(nnp if nrp is None else (nnp + nrp), 1024 * 1024):
                kw: dict[str, Any] = {
                    "blk_start": b0, "n_chunk": b1 - b0, "blk_sizes": szv,
                    "in_offsets": io[:n], "out_offsets": oo[:n],
                    "ws_in_offsets": _ws_offs(nnp, b0, b1),
                    "ws_piv_offsets": _ws_offs(szp, b0, b1),
                    "in_mats": inm.ravel(),
                    "lu_work": np.empty(max(1, int(np.sum(nnp[b0:b1]))), dt),
                    "piv_work": np.empty(max(1, int(np.sum(szp[b0:b1]))), np.int64),
                    "out_arr": outa.ravel(), "status_flags": flags[:n],
                    "symmetrize": int(sym),
                }
                if nrp is not None:
                    assert osv is not None and oev is not None
                    kw["own_starts"] = osv
                    kw["own_ends"] = oev
                    kw["ws_out_offsets"] = _ws_offs(nrp, b0, b1)
                    kw["rhs_work"] = np.empty(max(1, int(np.sum(nrp[b0:b1]))), dt)
                fn(**kw)

    def mg_batch_invert_blocks_f64(
        self, nb: int, sizes: Any, offs: Any, in_b: Any, out_i: Any, flags: Any,
        sym: int, nt: int,
    ) -> None:
        """Invert variable-size (or uniform small-k) real/complex blocks."""
        nb = int(nb)
        if nb <= 0:
            return
        ic = bool(np.iscomplexobj(in_b) or np.iscomplexobj(out_i))
        dt, szv, symb = _dt(ic), sizes[:nb], bool(int(sym))
        mk, xk = int(np.min(szv)), int(np.max(szv))
        eq_o = np.array_equal(offs[:nb], np.arange(nb, dtype=np.int64) * mk**2)
        if mk == xk and 1 <= mk <= _SMALL_K and eq_o:
            a3 = in_b[: nb * mk * mk].reshape(nb, mk, mk)
            aw = as_rc(0.5 * (a3 + np.swapaxes(a3, 1, 2)) if symb else a3, ic)
            o3, info = (
                out_i[: nb * mk * mk].reshape(nb, mk, mk), np.zeros(nb, np.int64),
            )
            with thread_scope(int(nt)):
                if symb and not ic:
                    _lp.compiled_small_cholesky_inv(mk)(
                        A=aw, b=np.broadcast_to(np.eye(mk), (nb, mk, mk)).copy(),
                        out=o3, info=info,
                    )
                    bad = np.nonzero(info != 0)[0]
                    if bad.size > 0:
                        sa = as_f64(aw[bad])
                        so, si = np.empty_like(sa), np.zeros(bad.size, np.int64)
                        _lp.compiled_small_inv(mk, dt.str)(A=sa, out=so, info=si)
                        o3[bad], info[bad] = so, si
                else:
                    _lp.compiled_small_inv(mk, dt.str)(A=aw, out=o3, info=info)
            if symb:
                o3[:] = 0.5 * (o3 + np.swapaxes(o3, 1, 2))
            flags[:nb] = _status_flags(info, o3)
            return
        self._run_lu_lir(
            "batch_invert_blocks", ic, nb, szv, None, None, offs, offs, in_b,
            out_i, flags, sym, nt,
        )

    def mg_batch_ras_own_rows_f64(
        self, npi: int, sizes: Any, osa: Any, oea: Any, io: Any, oo: Any,
        inm: Any, outr: Any, flags: Any, nt: int,
    ) -> None:
        """Compute RAS own-row inverse slices for variable-size/uniform blocks."""
        npi = int(npi)
        if npi <= 0:
            return
        ic = bool(np.iscomplexobj(inm) or np.iscomplexobj(outr))
        dt, szv, osv, oev = _dt(ic), sizes[:npi], osa[:npi], oea[:npi]
        nov = oev - osv
        mn, xn, mo, xo = (
            int(np.min(szv)), int(np.max(szv)), int(np.min(nov)), int(np.max(nov)),
        )
        eq_i = np.array_equal(io[:npi], np.arange(npi, dtype=np.int64) * mn**2)
        eq_o = np.array_equal(oo[:npi], np.arange(npi, dtype=np.int64) * (mo * mn))
        if (mn == xn and mo == xo and 1 <= mn <= _SMALL_K
                and 1 <= mo <= _SMALL_RAS and eq_i and eq_o):
            a3 = inm[: npi * mn * mn].reshape(npi, mn, mn)
            at = as_rc(np.swapaxes(a3, 1, 2), ic)
            rhs = np.zeros((npi, mn, mo), dtype=dt)
            rhs[
                np.arange(npi)[:, None], osv[:, None] + np.arange(mo)[None, :],
                np.arange(mo)[None, :],
            ] = 1.0
            sol, info = np.empty_like(rhs), np.zeros(npi, np.int64)
            with thread_scope(int(nt)):
                fn = _lp.compiled_small_lu_solve(mn, mo, dt.str)
                if mo == 1:
                    fn(A=at, b=rhs[:, :, 0].copy(), out=sol[:, :, 0], info=info)
                else:
                    fn(A=at, b=rhs, out=sol, info=info)
            o3 = outr[: npi * mo * mn].reshape(npi, mo, mn)
            o3[:] = np.swapaxes(sol, 1, 2)
            flags[:npi] = _status_flags(info, o3)
            return
        self._run_lu_lir(
            "batch_ras_own_rows", ic, npi, szv, osv, oev, io, oo, inm, outr,
            flags, 0, nt, np.maximum(szv, 0) * np.maximum(nov, 0),
        )

    def skel_id(
        self, *, dim: int, s_deg: int, multi_idx: np.ndarray,
        pts_starts: np.ndarray, pts_ends: np.ndarray, pts_xyz: np.ndarray,
        tol: float, max_entry: float, max_rank: int, s_cap: int,
        out_ranks: np.ndarray, out_skel_idx: np.ndarray,
        interp_offsets: np.ndarray, out_interp: np.ndarray, n_threads: int = 0,
    ) -> float:
        """Run chunked Strong-RRQR bounded skeleton ID across variable boxes."""
        nb = int(pts_starts.size)
        if nb <= 0:
            return 0.0
        di, npoly = int(dim), int(multi_idx.size) // int(dim)
        m, cnts = max(1, npoly), np.maximum(pts_ends - pts_starts, 0)
        mns, pf, mif = cnts * m, pts_xyz.ravel(), multi_idx.ravel()
        os2, obm = out_skel_idx.reshape(nb, int(s_cap)), np.zeros(nb)
        with thread_scope(int(n_threads)):
            for b0, b1 in _chunks(32 * mns + 40 * cnts, 8 * 1024**2):
                cs, ce = pts_starts[b0:b1], pts_ends[b0:b1]
                ne = ce > cs
                hp = bool(np.any(ne))
                bp, ph = (int(np.min(cs[ne])), int(np.max(ce[ne]))) if hp else (0, 0)
                cp, cm = max(1, ph - bp), max(1, int(np.sum(mns[b0:b1])))
                self._bundle["batched_bounded_skel_id"](
                    dim=di, s_deg=int(s_deg), n_poly=npoly, tol=float(tol),
                    max_entry=float(max_entry), max_rank=int(max_rank),
                    multi_idx=mif,
                    pts_starts=np.where(ne, cs - bp, 0).astype(np.int64, copy=False),
                    pts_ends=np.where(ne, ce - bp, 0).astype(np.int64, copy=False),
                    pts_xyz=(
                        pf[bp * di : ph * di] if hp and ph > bp else np.zeros(di)
                    ),
                    mn_offsets=_ws_offs(mns, b0, b1), a0_ws=np.empty(cm),
                    work_ws=np.empty(cm), t_mat_ws=np.empty(cm),
                    t_cand_ws=np.empty(cm), cn2_ws=np.empty(cp),
                    cn2_orig_ws=np.empty(cp), piv_ws=np.empty(cp, np.int64),
                    piv_init_ws=np.empty(cp, np.int64),
                    cand_piv_ws=np.empty(cp, np.int64), out_ranks=out_ranks[b0:b1],
                    out_skel_idx=os2[b0:b1], interp_offsets=interp_offsets[b0:b1],
                    out_interp=out_interp.ravel(), out_box_max=obm[b0:b1],
                )
        return float(np.max(obm))


@lru_cache(maxsize=1)
def load_omg_bie_aot_helpers() -> OmgBieHelperLibrary | None:
    """Compile (once, disk-cached) and return the pure-Loopty OMG facade."""
    b = load_omg_bie_stage_bundle()
    return OmgBieHelperLibrary(b) if b is not None else None


def omg_bie_aot_helpers_available() -> bool:
    """Return ``True`` iff the pure-Loopty OMG ``StageBundle`` is available."""
    return load_omg_bie_aot_helpers() is not None
