# SPDX-License-Identifier: MIT
"""Multi-ISA wheel AOT bundles, build hooks, and ``DispatchBundle`` dispatch."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from volumential._native.registry import get_aot_kernel_group
from volumential._runtime.native_compile import private_native_cache_dir


DEFAULT_WHEEL_AOT_SUBPATH: str = "volumential/_runtime/aot/_prebuilt"
ISA_ALIAS_MAP: Mapping[str, str] = {
    "baseline": "generic", "portable": "generic", "generic": "generic",
    "avx2": "x86_64_avx2", "x86_64_avx2": "x86_64_avx2",
    "avx512": "x86_64_avx512", "x86_64_avx512": "x86_64_avx512",
    "neon": "aarch64_neon", "aarch64_neon": "aarch64_neon",
    "dotprod": "aarch64_dotprod", "aarch64_dotprod": "aarch64_dotprod",
}
FallbackMode = Literal["auto", "aot", "dispatch", "numpy"]


def normalize_isa_name(isa: str) -> str:
    """Normalize an ISA alias or canonical target name for ``loopty.aot.wheel``."""
    raw = str(isa).strip()
    if not raw:
        raise ValueError("ISA target name must be a non-empty string")
    return ISA_ALIAS_MAP.get(raw.lower(), raw)


def normalize_isa_targets(
    isa_targets: Sequence[str | Any] | None,
) -> tuple[Any, ...] | None:
    """Normalize and deduplicate ISA target names or ``WheelISATarget`` specs."""
    if isa_targets is None:
        return None
    out, seen = [], set()
    for item in isa_targets:
        is_str = isinstance(item, str)
        val: Any = normalize_isa_name(item) if is_str else item
        key = val if is_str else str(getattr(item, "name", id(item)))
        if key not in seen:
            seen.add(key)
            out.append(val)
    return tuple(out)


def resolve_wheel_aot_dir(artifact_dir: str | Path | None = None) -> Path:
    """Return the directory containing optional prebuilt wheel AOT artifacts."""
    if artifact_dir is not None:
        return Path(artifact_dir)
    env = os.environ.get("VOLUMENTIAL_WHEEL_AOT_DIR")
    return Path(env) if env else Path(__file__).resolve().parent / "_prebuilt"


def _manifest_paths(manifest_or_dir: str | Path) -> tuple[Path, Path]:
    p = Path(manifest_or_dir)
    return (p, p / "manifest.json") if p.is_dir() else (p.parent, p)


def _load_manifest(manifest_path: Path) -> Any:
    from loopty.aot import AOTVerificationError
    from loopty.aot.wheel import WheelAOTManifest

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Wheel AOT manifest not found: {manifest_path}")
    try:
        return WheelAOTManifest.load(manifest_path)
    except Exception as exc:
        raise AOTVerificationError(
            f"Malformed wheel AOT manifest at {manifest_path}: {exc}"
        ) from exc


def _infer_dims(term: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    filled = dict(kwargs)
    if term is None or not hasattr(term, "params"):
        return filled
    params = tuple(term.params)
    pnames = {str(p) for p, _ in params}
    for pname, ptype in params:
        axes = getattr(ptype, "axes", None)
        shape = getattr(filled.get(pname), "shape", None)
        if axes is not None and shape is not None and len(shape) == len(axes):
            for axis, ext in zip(axes, shape, strict=False):
                aname = getattr(axis, "name", None)
                if isinstance(aname, str) and aname in pnames:
                    filled.setdefault(aname, int(ext))
    return filled


class _FallbackKernelHandle:
    def __init__(
        self, name: str, *, term: Any, runner: Callable[..., Any],
        dispatch_bundle: Any | None = None,
    ) -> None:
        self.name, self._term = name, term
        self._runner, self.dispatch_bundle = runner, dispatch_bundle

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return (
            self._runner(*args, **kwargs) if args
            else self._runner(**_infer_dims(self._term, kwargs))
        )

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        if self.dispatch_bundle is not None:
            return (
                self.dispatch_bundle.bind(*args, **kwargs) if args
                else self.dispatch_bundle.bind(**_infer_dims(self._term, kwargs))
            )
        b_kw = dict(kwargs) if args else _infer_dims(self._term, kwargs)
        b_args = tuple(args)

        def _call(*oa: Any, **okw: Any) -> Any:
            if oa:
                return self._runner(*oa, **okw)
            return self._runner(
                *b_args, **_infer_dims(self._term, {**b_kw, **okw})
            )

        return _call


class FallbackDispatchBundle:
    """Pure-Python or :class:`loopty.DispatchBundle` fallback for AOT bundles."""

    def __init__(
        self, bundle_name: str, handles: Mapping[str, _FallbackKernelHandle],
        *, mode: Literal["dispatch", "numpy"],
    ) -> None:
        self.bundle_name, self.selected_isa = bundle_name, mode
        self.from_wheel, self.sha256, self.sha256_verified = False, "", False
        self.load_time_ms: float = 0.0
        self.evidence_summary: tuple[str, ...] = ()
        self._handles = dict(handles)
        self.kernel_names = self.function_names = tuple(self._handles)
        self.dispatch_bundles = {
            k: h.dispatch_bundle for k, h in self._handles.items()
            if h.dispatch_bundle is not None
        }

    def __getitem__(self, name: str) -> _FallbackKernelHandle:
        if name not in self._handles:
            raise KeyError(
                f"Kernel {name!r} not found in fallback bundle "
                f"{self.bundle_name!r} (available: {list(self.kernel_names)!r})"
            )
        return self._handles[name]

    def __getattr__(self, name: str) -> Any:
        handles = self.__dict__.get("_handles")
        if handles is not None and name in handles:
            return handles[name]
        raise AttributeError(
            f"{type(self).__name__}({self.bundle_name!r}) has no attribute {name!r}"
        )

    def bind(self, kernel_name: str, *args: Any, **kwargs: Any) -> Any:
        """Bind buffers for *kernel_name* into a reusable fast-path callable."""
        return self[kernel_name].bind(*args, **kwargs)

    def stats(self) -> dict[str, Any]:
        """Return structured dispatch statistics for every wrapped kernel."""
        return {
            "bundle_name": self.bundle_name, "mode": self.selected_isa,
            "from_wheel": self.from_wheel,
            "kernels": {
                k: (
                    h.dispatch_bundle.stats() if h.dispatch_bundle is not None
                    else {"mode": self.selected_isa}
                )
                for k, h in self._handles.items()
            },
        }

    def __repr__(self) -> str:
        return (
            f"FallbackDispatchBundle(bundle={self.bundle_name!r}, "
            f"mode={self.selected_isa!r}, kernels={list(self.kernel_names)!r})"
        )


def build_bundle_spec(
    bundle: str = "core", *, openmp: bool = True, opt_level: int = 3,
    verify_readback: bool | Literal["strict"] = True,
    extra_flags: Sequence[str] = (),
) -> Any:
    """Build a :class:`loopty.aot.wheel.WheelAOTBundleSpec` from a group name."""
    from loopty.aot.wheel import WheelAOTBundleSpec

    spec = get_aot_kernel_group(bundle)
    ext = (
        tuple(spec.build_external_modules("c"))
        if spec.build_external_modules is not None else ()
    )
    return WheelAOTBundleSpec(
        name=spec.name, kernels=spec.build_kernels("c"), external_modules=ext,
        openmp=openmp, opt_level=opt_level, verify_readback=verify_readback,
        extra_flags=tuple(str(f) for f in extra_flags if str(f)),
        description=spec.description,
    )


def build_wheel_aot_artifacts(
    bundles: str | Sequence[Any] | Mapping[str, Any] = ("core",),
    output_dir: str | Path | None = None, *,
    isa_targets: Sequence[str | Any] | None = None,
    openmp: bool | None = True, opt_level: int | None = 3,
    verify_readback: bool | Literal["strict"] | None = True,
    extra_flags: Sequence[str] = (), explicit_cc: str | None = None,
    skip_unsupported_isa: bool = True,
) -> Any:
    """Compile multi-ISA wheel AOT shared libraries and a SHA-256 manifest."""
    from loopty.aot.wheel import build_wheel_aot_artifacts as _build

    bkw: dict[str, Any] = {
        "openmp": True if openmp is None else bool(openmp),
        "opt_level": 3 if opt_level is None else int(opt_level),
        "verify_readback": True if verify_readback is None else verify_readback,
        "extra_flags": extra_flags,
    }
    res = lambda x: build_bundle_spec(x, **bkw) if isinstance(x, str) else x  # noqa: E731
    if isinstance(bundles, str):
        specs: Any = {bundles: res(bundles)}
    elif isinstance(bundles, Mapping):
        specs = {str(k): res(v) for k, v in bundles.items()}
    elif isinstance(bundles, Sequence) and not isinstance(
        bundles, (bytes, bytearray)
    ):
        if not bundles:
            raise ValueError(
                "build_wheel_aot_artifacts requires at least one bundle"
            )
        specs = [res(x) for x in bundles]
    else:
        specs = bundles
    return _build(
        specs, resolve_wheel_aot_dir(output_dir),
        isa_targets=normalize_isa_targets(isa_targets), openmp=openmp,
        opt_level=opt_level, verify_readback=verify_readback,
        extra_flags=extra_flags, explicit_cc=explicit_cc,
        skip_unsupported_isa=skip_unsupported_isa,
    )


def verify_wheel_manifest(
    manifest_or_dir: str | Path, *,
    bundle: str | None = None, isa: str | None = None,
) -> dict[str, dict[str, str]]:
    """Fail-closed SHA-256 verification of wheel AOT artifacts against manifest."""
    base_dir, mpath = _manifest_paths(manifest_or_dir)
    man = _load_manifest(mpath)
    n_isa = normalize_isa_name(isa) if isa is not None else None
    if bundle is not None:
        rec = man.get_bundle(bundle)
        if n_isa is not None and n_isa not in rec.isa_artifacts:
            raise KeyError(
                f"ISA {n_isa!r} not present in bundle {bundle!r} "
                f"(available: {sorted(rec.isa_artifacts)!r})"
            )
        man.verify_bundle(base_dir, bundle, isa=n_isa)
        ks = (n_isa,) if n_isa is not None else sorted(rec.isa_artifacts)
        return {bundle: {k: rec.isa_artifacts[k].sha256 for k in ks}}
    man.verify_all(base_dir)
    return {
        b: {
            k: man.bundles[b].isa_artifacts[k].sha256
            for k in sorted(man.bundles[b].isa_artifacts)
        }
        for b in man.bundle_names
    }


def select_runtime_isa(
    manifest_or_dir: str | Path, bundle: str = "core", *,
    host_isa: Any = None, isa_override: str | None = None,
) -> str | None:
    """Select the highest host-compatible ISA recorded in a wheel manifest."""
    from loopty.aot.wheel import select_wheel_isa

    rec = _load_manifest(_manifest_paths(manifest_or_dir)[1]).get_bundle(bundle)
    ov = normalize_isa_name(isa_override) if isa_override is not None else None
    return select_wheel_isa(rec.isa_artifacts, host_isa=host_isa, isa_override=ov)


def make_kernel_dispatch_bundle(
    kernel_or_stage: Any, *, targets: Sequence[str] = ("c",),
    fallback_order: Sequence[str] = ("c",), max_cache_entries: int = 64,
    verify_readback: bool | Literal["strict"] = False, **kwargs: Any,
) -> Any:
    """Construct a thread-safe :class:`loopty.DispatchBundle` for a kernel."""
    from loopty import DispatchBundle

    return DispatchBundle(
        kernel_or_stage, targets=targets, fallback_order=fallback_order,
        max_cache_entries=max_cache_entries, verify_readback=verify_readback,
        **kwargs,
    )


def core_kernel_dispatch_bundles(
    *, targets: Sequence[str] = ("c",), max_cache_entries: int = 64
) -> dict[str, Any]:
    """Return :class:`loopty.DispatchBundle` instances for Layer-0 core kernels."""
    from volumential._runtime.tensor_ops import (
        copy_2d_contiguous_kernel,
        transpose_2d_kernel,
    )

    def _mk(lp: str) -> Callable[[Any], Any]:
        return lambda s: s.parallel(s.loop(lp))

    return {
        k: make_kernel_dispatch_bundle(
            knl, targets=targets, schedule_factory=_mk(lp),
            max_cache_entries=max_cache_entries, name=f"volumential_{k}",
        )
        for k, knl, lp in (
            ("copy_2d", copy_2d_contiguous_kernel, "i"),
            ("transpose_2d", transpose_2d_kernel, "j"),
        )
    }


def load_dispatch_bundle(
    bundle: str = "core", *, artifact_dir: str | Path | None = None,
    verify_sha256: bool = True, isa_override: str | None = None,
    host_isa: Any = None, auto_fallback: bool = True,
    fallback_mode: FallbackMode = "auto",
    fallback_cache_dir: str | Path | None = None,
    cache_fallback: bool = True, openmp: bool = True, opt_level: int = 3,
) -> Any:
    """Load a verified multi-ISA wheel AOT bundle, or cleanly fall back."""
    from loopty.aot import AOTError, AOTVerificationError
    from loopty.aot.wheel import load_wheel_aot_bundle

    if fallback_mode not in ("auto", "aot", "dispatch", "numpy"):
        raise ValueError(
            f"Unsupported fallback_mode {fallback_mode!r}; "
            "expected 'auto', 'aot', 'dispatch', or 'numpy'"
        )
    base_dir = resolve_wheel_aot_dir(artifact_dir)
    mpath = base_dir / "manifest.json"
    n_isa = normalize_isa_name(isa_override) if isa_override is not None else None
    common = {
        "verify_sha256": verify_sha256,
        "isa_override": n_isa,
        "host_isa": host_isa,
    }
    if mpath.is_file():
        man = _load_manifest(mpath)
        if bundle in man.bundles:
            try:
                return load_wheel_aot_bundle(
                    base_dir, bundle, fallback_builder=None, **common
                )
            except AOTVerificationError:
                raise
            except AOTError:
                if n_isa is not None or not auto_fallback:
                    raise
        elif not auto_fallback:
            raise KeyError(
                f"Bundle {bundle!r} not found in {mpath} "
                f"(available: {list(man.bundle_names)!r})"
            )
    elif not auto_fallback:
        raise FileNotFoundError(
            f"Precompiled wheel AOT manifest not found at {mpath} "
            f"for bundle {bundle!r} (pass auto_fallback=True to fall back)"
        )
    eff: Literal["aot", "dispatch", "numpy"]
    if fallback_mode == "auto":
        from volumential._runtime.native_c_backend import find_c_compiler

        eff = "aot" if find_c_compiler() is not None else "numpy"
    else:
        eff = fallback_mode
    if eff == "aot":
        cdir = (
            Path(fallback_cache_dir) if fallback_cache_dir is not None
            else private_native_cache_dir("wheel_aot_fallback")
        )
        return load_wheel_aot_bundle(
            base_dir, bundle,
            fallback_builder=lambda: build_bundle_spec(
                bundle, openmp=openmp, opt_level=opt_level
            ),
            cache_fallback=cache_fallback, fallback_cache_dir=cdir, **common,
        )
    handles: dict[str, _FallbackKernelHandle] = {}
    for kname, sched in get_aot_kernel_group(bundle).build_kernels("c").items():
        term = getattr(sched, "term", None)
        if eff == "dispatch":
            db = make_kernel_dispatch_bundle(sched, name=kname)
            handles[kname] = _FallbackKernelHandle(
                kname, term=term, runner=db, dispatch_bundle=db
            )
        else:
            src = getattr(sched, "source", None)
            if not callable(src):
                raise RuntimeError(
                    f"Kernel {kname!r} in bundle {bundle!r} has no NumPy source"
                )
            handles[kname] = _FallbackKernelHandle(kname, term=term, runner=src)
    return FallbackDispatchBundle(bundle, handles, mode=eff)


def volumential_wheel_bundles(
    bundles: Sequence[str] = ("core",), *, openmp: bool = True, opt_level: int = 3,
    verify_readback: bool | Literal["strict"] = True,
    extra_flags: Sequence[str] = (),
) -> dict[str, Any]:
    """Return ``{name: WheelAOTBundleSpec}`` for wheel AOT compilation."""
    kw: dict[str, Any] = {
        "openmp": openmp, "opt_level": opt_level,
        "verify_readback": verify_readback, "extra_flags": extra_flags,
    }
    return {b: build_bundle_spec(b, **kw) for b in bundles}


def _prep_hook(
    bundles: Sequence[str] = ("core",), *,
    isa_targets: Sequence[str | Any] | None = None, openmp: bool = True,
    opt_level: int = 3, verify_readback: bool | Literal["strict"] = True,
    skip_unsupported_isa: bool = True, extra_flags: Sequence[str] = (),
) -> tuple[Callable[[], dict[str, Any]], dict[str, Any]]:
    def _specs() -> dict[str, Any]:
        return volumential_wheel_bundles(
            bundles, openmp=openmp, opt_level=opt_level,
            verify_readback=verify_readback, extra_flags=extra_flags,
        )

    return _specs, {
        "isa_targets": normalize_isa_targets(isa_targets), "openmp": openmp,
        "opt_level": opt_level, "verify_readback": verify_readback,
        "skip_unsupported_isa": skip_unsupported_isa, "extra_flags": extra_flags,
    }


def hatch_wheel_hook(
    out_dir: str | Path, build_data: dict[str, Any] | None = None, *,
    bundles: Sequence[str] = ("core",),
    package_prefix: str = DEFAULT_WHEEL_AOT_SUBPATH, **kwargs: Any,
) -> Any:
    """Compile wheel AOT artifacts and register them in Hatchling ``build_data``."""
    from loopty.aot.wheel import hatch_hook

    sfn, opts = _prep_hook(bundles, **kwargs)
    return hatch_hook(
        sfn(), out_dir, build_data, package_prefix=package_prefix, **opts
    )


def make_volumential_hatch_hook(
    *, bundles: Sequence[str] = ("core",),
    package_subpath: str = DEFAULT_WHEEL_AOT_SUBPATH,
    build_dir_name: str = ".volumential_wheel_aot", **kwargs: Any,
) -> type[Any]:
    """Return a ready-to-use Hatchling ``BuildHookInterface`` subclass."""
    from loopty.aot.wheel import make_hatch_build_hook

    sfn, opts = _prep_hook(bundles, **kwargs)
    return make_hatch_build_hook(
        sfn, package_subpath=package_subpath,
        build_dir_name=build_dir_name, **opts,
    )


def run_setuptools_aot_build(
    build_lib: str | Path, *, bundles: Sequence[str] = ("core",),
    package_subpath: str = DEFAULT_WHEEL_AOT_SUBPATH, **kwargs: Any,
) -> Any:
    """Compile wheel AOT artifacts into a setuptools ``build_lib`` directory."""
    from loopty.aot.wheel import run_build_ext_aot

    sfn, opts = _prep_hook(bundles, **kwargs)
    return run_build_ext_aot(sfn(), build_lib, package_subpath, **opts)


def make_volumential_setuptools_build_ext(
    *, bundles: Sequence[str] = ("core",),
    package_subpath: str = DEFAULT_WHEEL_AOT_SUBPATH, **kwargs: Any,
) -> type[Any]:
    """Return a setuptools ``build_ext`` command subclass for wheel AOT builds."""
    from loopty.aot.wheel import make_setuptools_build_ext

    sfn, opts = _prep_hook(bundles, **kwargs)
    return make_setuptools_build_ext(sfn, package_subpath=package_subpath, **opts)


__all__ = [
    "DEFAULT_WHEEL_AOT_SUBPATH", "ISA_ALIAS_MAP",
    "FallbackDispatchBundle", "FallbackMode",
    "build_bundle_spec", "build_wheel_aot_artifacts",
    "core_kernel_dispatch_bundles", "hatch_wheel_hook",
    "load_dispatch_bundle", "make_kernel_dispatch_bundle",
    "make_volumential_hatch_hook", "make_volumential_setuptools_build_ext",
    "normalize_isa_name", "normalize_isa_targets", "resolve_wheel_aot_dir",
    "run_setuptools_aot_build", "select_runtime_isa",
    "verify_wheel_manifest", "volumential_wheel_bundles",
]
