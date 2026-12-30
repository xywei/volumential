# SPDX-License-Identifier: MIT
"""Multi-ISA wheel AOT bundles and ``loopty.DispatchBundle`` runtime dispatch.

Wires :mod:`loopty.aot.wheel` and :class:`loopty.DispatchBundle` into Layer 0
of :mod:`volumential` with:

- Multi-ISA precompiled wheel builds (e.g. ``baseline`` / ``generic``,
  ``avx2`` / ``x86_64_avx2``, ``avx512`` / ``x86_64_avx512``,
  ``neon`` / ``aarch64_neon``) with deterministic SHA-256 ``manifest.json``,
- Fail-closed SHA-256 verification and runtime CPUID ISA selection via
  :func:`loopty.aot.wheel.load_wheel_aot_bundle` and
  :func:`loopty.aot.wheel.select_wheel_isa`,
- Unified thread-safe :class:`loopty.DispatchBundle` construction for
  specializing Layer-0 kernels with ``CallPlan`` validation and ``.bind()``,
- Seamless pure-Python / sdist / source-install fallback when precompiled wheel
  artifacts are absent (on-demand cached AOT, :class:`loopty.DispatchBundle`,
  or pure-NumPy reference execution with zero required binaries).

All ``loopty`` and ``numpy`` imports are strictly lazy so importing
:mod:`volumential._runtime.aot` remains lightweight and free of optional GPU
dependencies.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from volumential._native.registry import get_aot_kernel_group
from volumential._runtime.native_compile import private_native_cache_dir


#: Package-relative directory holding optional precompiled wheel AOT binaries.
DEFAULT_WHEEL_AOT_SUBPATH: str = "volumential/_runtime/aot/_prebuilt"

#: Short ISA aliases mapped to canonical ``loopty.aot.wheel`` target names.
ISA_ALIAS_MAP: Mapping[str, str] = {
    "baseline": "generic",
    "portable": "generic",
    "generic": "generic",
    "avx2": "x86_64_avx2",
    "x86_64_avx2": "x86_64_avx2",
    "avx512": "x86_64_avx512",
    "x86_64_avx512": "x86_64_avx512",
    "neon": "aarch64_neon",
    "aarch64_neon": "aarch64_neon",
    "dotprod": "aarch64_dotprod",
    "aarch64_dotprod": "aarch64_dotprod",
}

#: Allowed fallback modes when precompiled wheel artifacts are absent.
FallbackMode = Literal["auto", "aot", "dispatch", "numpy"]


def normalize_isa_name(isa: str) -> str:
    """Normalize an ISA alias or canonical target name for ``loopty.aot.wheel``.

    Accepts ergonomic aliases such as ``"baseline"``, ``"avx2"``,
    ``"avx512"``, ``"neon"``, and ``"dotprod"`` as well as canonical
    :data:`loopty.aot.wheel.WHEEL_ISA_TARGETS` keys.
    """
    raw = str(isa).strip()
    if not raw:
        raise ValueError("ISA target name must be a non-empty string")
    return ISA_ALIAS_MAP.get(raw.lower(), raw)


def normalize_isa_targets(
    isa_targets: Sequence[str | Any] | None,
) -> tuple[Any, ...] | None:
    """Normalize a sequence of ISA target names or ``WheelISATarget`` specs.

    Preserves order while removing duplicate targets. Returns ``None`` when
    *isa_targets* is ``None`` so ``loopty.aot.wheel`` chooses the default
    host-supported ISA set.
    """
    if isa_targets is None:
        return None
    normalized: list[Any] = []
    seen: set[str] = set()
    for item in isa_targets:
        if isinstance(item, str):
            norm = normalize_isa_name(item)
            key = norm
            val: Any = norm
        else:
            key = str(getattr(item, "name", id(item)))
            val = item
        if key not in seen:
            seen.add(key)
            normalized.append(val)
    return tuple(normalized)


def resolve_wheel_aot_dir(artifact_dir: str | Path | None = None) -> Path:
    """Return the directory containing optional prebuilt wheel AOT artifacts.

    Resolution order:

    1. Explicit *artifact_dir* argument when provided,
    2. ``VOLUMENTIAL_WHEEL_AOT_DIR`` environment variable when set,
    3. Package-local ``volumential/_runtime/aot/_prebuilt`` directory.
    """
    if artifact_dir is not None:
        return Path(artifact_dir)
    env_dir = os.environ.get("VOLUMENTIAL_WHEEL_AOT_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent / "_prebuilt"


def _resolve_manifest_and_dir(manifest_or_dir: str | Path) -> tuple[Path, Path]:
    """Resolve *manifest_or_dir* into ``(base_dir, manifest_path)``."""
    path = Path(manifest_or_dir)
    if path.is_dir():
        return path, path / "manifest.json"
    return path.parent, path


def _infer_missing_scalar_dims(
    term: Any,
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Infer omitted ``Nat`` dimension arguments from array shapes on *term*.

    Mirrors ``AOTLibrary`` automatic dimension inference so fallback bundles
    accept the same concise keyword arguments (e.g. ``src=..., out=...``) as
    precompiled wheel ``.so`` bundles.
    """
    filled = dict(kwargs)
    if term is None or not hasattr(term, "params"):
        return filled

    params = tuple(term.params)
    param_names = {str(pname) for pname, _ in params}
    inferred: dict[str, int] = {}
    for pname, ptype in params:
        axes = getattr(ptype, "axes", None)
        if axes is None or pname not in filled:
            continue
        arr = filled[pname]
        shape = getattr(arr, "shape", None)
        if shape is None or len(shape) != len(axes):
            continue
        for axis, extent in zip(axes, shape, strict=False):
            axis_name = getattr(axis, "name", None)
            if (
                isinstance(axis_name, str)
                and axis_name in param_names
                and axis_name not in filled
                and axis_name not in inferred
            ):
                inferred[axis_name] = int(extent)
    filled.update(inferred)
    return filled


class _FallbackKernelHandle:
    """Callable kernel handle with ``AOTLibrary``-compatible dimension inference."""

    def __init__(
        self,
        name: str,
        *,
        term: Any,
        runner: Callable[..., Any],
        dispatch_bundle: Any | None = None,
    ) -> None:
        self.name = name
        self._term = term
        self._runner = runner
        self.dispatch_bundle = dispatch_bundle

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Invoke the fallback kernel, inferring omitted dimension scalars."""
        if args:
            return self._runner(*args, **kwargs)
        filled = _infer_missing_scalar_dims(self._term, kwargs)
        return self._runner(**filled)

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        """Bind buffers into a reusable callable via ``DispatchBundle.bind``."""
        if self.dispatch_bundle is not None:
            if args:
                return self.dispatch_bundle.bind(*args, **kwargs)
            filled = _infer_missing_scalar_dims(self._term, kwargs)
            return self.dispatch_bundle.bind(**filled)

        bound_kwargs = (
            dict(kwargs) if args else _infer_missing_scalar_dims(self._term, kwargs)
        )
        bound_args = tuple(args)

        def _call_bound(*override_args: Any, **override_kwargs: Any) -> Any:
            if override_args:
                return self._runner(*override_args, **override_kwargs)
            merged = {**bound_kwargs, **override_kwargs}
            return self._runner(
                *bound_args,
                **_infer_missing_scalar_dims(self._term, merged),
            )

        return _call_bound


class FallbackDispatchBundle:
    """Pure-Python or :class:`loopty.DispatchBundle` fallback for AOT bundles.

    Exposes the same kernel-attribute interface and metadata fields as
    :class:`loopty.aot.wheel.LoadedWheelAOTBundle` so callers work identically
    with or without precompiled wheel binaries.
    """

    def __init__(
        self,
        bundle_name: str,
        handles: Mapping[str, _FallbackKernelHandle],
        *,
        mode: Literal["dispatch", "numpy"],
    ) -> None:
        self.bundle_name: str = bundle_name
        self.selected_isa: str = mode
        self.from_wheel: bool = False
        self.sha256: str = ""
        self.sha256_verified: bool = False
        self.load_time_ms: float = 0.0
        self.evidence_summary: tuple[str, ...] = ()
        self._handles: dict[str, _FallbackKernelHandle] = dict(handles)
        self.kernel_names: tuple[str, ...] = tuple(self._handles.keys())
        self.function_names: tuple[str, ...] = self.kernel_names
        self.dispatch_bundles: dict[str, Any] = {
            k: h.dispatch_bundle
            for k, h in self._handles.items()
            if h.dispatch_bundle is not None
        }

    def __getitem__(self, name: str) -> _FallbackKernelHandle:
        """Return the callable handle for kernel *name*."""
        if name not in self._handles:
            raise KeyError(
                f"Kernel {name!r} not found in fallback bundle "
                f"{self.bundle_name!r} (available: {list(self.kernel_names)!r})"
            )
        return self._handles[name]

    def __getattr__(self, name: str) -> Any:
        """Resolve registered kernel handles as attributes."""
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
            "bundle_name": self.bundle_name,
            "mode": self.selected_isa,
            "from_wheel": self.from_wheel,
            "kernels": {
                k: (
                    h.dispatch_bundle.stats()
                    if h.dispatch_bundle is not None
                    else {"mode": self.selected_isa}
                )
                for k, h in self._handles.items()
            },
        }

    def __repr__(self) -> str:
        """Return a concise diagnostic representation of the fallback bundle."""
        return (
            f"FallbackDispatchBundle(bundle={self.bundle_name!r}, "
            f"mode={self.selected_isa!r}, kernels={list(self.kernel_names)!r})"
        )


def build_bundle_spec(
    bundle: str = "core",
    *,
    openmp: bool = True,
    opt_level: int = 3,
    verify_readback: bool | Literal["strict"] = True,
    extra_flags: Sequence[str] = (),
) -> Any:
    """Build a :class:`loopty.aot.wheel.WheelAOTBundleSpec` from a registered group.

    Reads the Layer-0/registered bundle from :mod:`volumential._native.registry`
    and packages both verified Loopty schedules and any declared
    ``AOTExternalCModule`` helpers into a ``WheelAOTBundleSpec``.
    """
    from loopty.aot.wheel import WheelAOTBundleSpec

    spec = get_aot_kernel_group(bundle)
    kernels = spec.build_kernels("c")
    ext_mods = (
        tuple(spec.build_external_modules("c"))
        if spec.build_external_modules is not None
        else ()
    )
    return WheelAOTBundleSpec(
        name=spec.name,
        kernels=kernels,
        external_modules=ext_mods,
        openmp=openmp,
        opt_level=opt_level,
        verify_readback=verify_readback,
        extra_flags=tuple(str(f) for f in extra_flags if str(f)),
        description=spec.description,
    )


def _normalize_bundle_inputs(
    bundles: str | Sequence[Any] | Mapping[str, Any],
    *,
    openmp: bool,
    opt_level: int,
    verify_readback: bool | Literal["strict"],
    extra_flags: Sequence[str],
) -> Any:
    """Convert registered bundle names or Loopty specs for ``loopty.aot.wheel``."""
    if isinstance(bundles, str):
        return {
            bundles: build_bundle_spec(
                bundles,
                openmp=openmp,
                opt_level=opt_level,
                verify_readback=verify_readback,
                extra_flags=extra_flags,
            )
        }
    if isinstance(bundles, Mapping):
        resolved_map: dict[str, Any] = {}
        for key, val in bundles.items():
            if isinstance(val, str):
                resolved_map[str(key)] = build_bundle_spec(
                    val,
                    openmp=openmp,
                    opt_level=opt_level,
                    verify_readback=verify_readback,
                    extra_flags=extra_flags,
                )
            else:
                resolved_map[str(key)] = val
        return resolved_map
    if isinstance(bundles, Sequence) and not isinstance(bundles, (bytes, bytearray)):
        if not bundles:
            raise ValueError(
                "build_wheel_aot_artifacts requires at least one bundle"
            )
        resolved_list: list[Any] = []
        for item in bundles:
            if isinstance(item, str):
                resolved_list.append(
                    build_bundle_spec(
                        item,
                        openmp=openmp,
                        opt_level=opt_level,
                        verify_readback=verify_readback,
                        extra_flags=extra_flags,
                    )
                )
            else:
                resolved_list.append(item)
        return resolved_list
    return bundles


def build_wheel_aot_artifacts(
    bundles: str | Sequence[Any] | Mapping[str, Any] = ("core",),
    output_dir: str | Path | None = None,
    *,
    isa_targets: Sequence[str | Any] | None = None,
    openmp: bool | None = True,
    opt_level: int | None = 3,
    verify_readback: bool | Literal["strict"] | None = True,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    skip_unsupported_isa: bool = True,
) -> Any:
    """Compile multi-ISA wheel AOT shared libraries and a SHA-256 manifest.

    Parameters
    ----------
    bundles:
        Registered Volumential bundle name(s) (e.g. ``"core"`` or
        ``("core",)``), :class:`loopty.aot.wheel.WheelAOTBundleSpec` objects,
        ``StageBundle`` instances, or a ``{name: kernels}`` mapping.
    output_dir:
        Destination directory for ``<bundle>_<isa>.so`` and ``manifest.json``.
        Defaults to :func:`resolve_wheel_aot_dir`.
    isa_targets:
        Optional ISA target sequence (accepts aliases such as ``"baseline"``,
        ``"avx2"``, ``"avx512"`` as well as canonical ``loopty.aot.wheel``
        target names). Defaults to compiler-supported host targets.
    openmp:
        Whether to enable OpenMP in compiled shared libraries.
    opt_level:
        C compiler optimization level (``0`` to ``3``).
    verify_readback:
        Whether to run Loopty C99 readback verification before compilation.
    extra_flags:
        Additional C compiler flags appended to each ISA build.
    explicit_cc:
        Optional explicit C compiler path.
    skip_unsupported_isa:
        Skip ISA targets unsupported by the local C compiler instead of failing.

    Returns
    -------
    loopty.aot.wheel.WheelAOTManifest
        Deterministic SHA-256 manifest written to ``<output_dir>/manifest.json``.
    """
    from loopty.aot.wheel import build_wheel_aot_artifacts as _loopty_build_wheel

    dest = resolve_wheel_aot_dir(output_dir)
    norm_isas = normalize_isa_targets(isa_targets)
    eff_omp = True if openmp is None else bool(openmp)
    eff_opt = 3 if opt_level is None else int(opt_level)
    eff_rb: bool | Literal["strict"] = (
        True if verify_readback is None else verify_readback
    )
    bundle_specs = _normalize_bundle_inputs(
        bundles,
        openmp=eff_omp,
        opt_level=eff_opt,
        verify_readback=eff_rb,
        extra_flags=extra_flags,
    )
    return _loopty_build_wheel(
        bundle_specs,
        dest,
        isa_targets=norm_isas,
        openmp=openmp,
        opt_level=opt_level,
        verify_readback=verify_readback,
        extra_flags=extra_flags,
        explicit_cc=explicit_cc,
        skip_unsupported_isa=skip_unsupported_isa,
    )


def verify_wheel_manifest(
    manifest_or_dir: str | Path,
    *,
    bundle: str | None = None,
    isa: str | None = None,
) -> dict[str, dict[str, str]]:
    """Fail-closed SHA-256 verification of wheel AOT artifacts against manifest.

    Raises :class:`FileNotFoundError` if ``manifest.json`` is missing and
    :class:`loopty.aot.AOTVerificationError` if the manifest is malformed, a
    referenced shared library is missing, or any SHA-256 digest mismatches.
    """
    from loopty.aot import AOTVerificationError
    from loopty.aot.wheel import WheelAOTManifest

    base_dir, manifest_path = _resolve_manifest_and_dir(manifest_or_dir)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Wheel AOT manifest not found: {manifest_path}")
    try:
        manifest = WheelAOTManifest.load(manifest_path)
    except Exception as exc:
        raise AOTVerificationError(
            f"Malformed wheel AOT manifest at {manifest_path}: {exc}"
        ) from exc

    norm_isa = normalize_isa_name(isa) if isa is not None else None
    if bundle is not None:
        if norm_isa is not None:
            record = manifest.get_bundle(bundle)
            if norm_isa not in record.isa_artifacts:
                raise KeyError(
                    f"ISA {norm_isa!r} not present in bundle {bundle!r} "
                    f"(available: {sorted(record.isa_artifacts)!r})"
                )
        manifest.verify_bundle(base_dir, bundle, isa=norm_isa)
        rec = manifest.get_bundle(bundle)
        if norm_isa is not None:
            return {bundle: {norm_isa: rec.isa_artifacts[norm_isa].sha256}}
        return {
            bundle: {
                k: rec.isa_artifacts[k].sha256 for k in sorted(rec.isa_artifacts)
            }
        }

    manifest.verify_all(base_dir)
    return {
        bname: {
            k: manifest.bundles[bname].isa_artifacts[k].sha256
            for k in sorted(manifest.bundles[bname].isa_artifacts)
        }
        for bname in manifest.bundle_names
    }


def select_runtime_isa(
    manifest_or_dir: str | Path,
    bundle: str = "core",
    *,
    host_isa: Any = None,
    isa_override: str | None = None,
) -> str | None:
    """Select the highest host-compatible ISA recorded in a wheel manifest."""
    from loopty.aot.wheel import WheelAOTManifest, select_wheel_isa

    _, manifest_path = _resolve_manifest_and_dir(manifest_or_dir)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Wheel AOT manifest not found: {manifest_path}")
    manifest = WheelAOTManifest.load(manifest_path)
    record = manifest.get_bundle(bundle)
    norm_override = (
        normalize_isa_name(isa_override) if isa_override is not None else None
    )
    return select_wheel_isa(
        record.isa_artifacts,
        host_isa=host_isa,
        isa_override=norm_override,
    )


def make_kernel_dispatch_bundle(
    kernel_or_stage: Any,
    *,
    targets: Sequence[str] = ("c",),
    schedule_factory: Callable[..., Any] | None = None,
    fallback_order: Sequence[str] = ("c",),
    max_cache_entries: int = 64,
    compile_options: Mapping[str, Any] | None = None,
    preset: Any = None,
    verify_readback: bool | Literal["strict"] = False,
    name: str | None = None,
) -> Any:
    """Construct a thread-safe :class:`loopty.DispatchBundle` for a kernel."""
    from loopty import DispatchBundle

    return DispatchBundle(
        kernel_or_stage,
        targets=targets,
        schedule_factory=schedule_factory,
        fallback_order=fallback_order,
        max_cache_entries=max_cache_entries,
        compile_options=compile_options,
        preset=preset,
        verify_readback=verify_readback,
        name=name,
    )


def core_kernel_dispatch_bundles(
    *,
    targets: Sequence[str] = ("c",),
    max_cache_entries: int = 64,
) -> dict[str, Any]:
    """Return :class:`loopty.DispatchBundle` instances for Layer-0 core kernels.

    Covers the Layer-0 ``copy_2d`` and ``transpose_2d`` Loopty ``@kernel``
    primitives with polymorphic dtype specialization and ``.bind()`` support.
    """
    from volumential._runtime.tensor_ops import (
        copy_2d_contiguous_kernel,
        transpose_2d_kernel,
    )

    def _copy_sched(sched: Any) -> Any:
        return sched.parallel(sched.loop("i"))

    def _transpose_sched(sched: Any) -> Any:
        return sched.parallel(sched.loop("j"))

    return {
        "copy_2d": make_kernel_dispatch_bundle(
            copy_2d_contiguous_kernel,
            targets=targets,
            schedule_factory=_copy_sched,
            fallback_order=("c",),
            max_cache_entries=max_cache_entries,
            name="volumential_copy_2d",
        ),
        "transpose_2d": make_kernel_dispatch_bundle(
            transpose_2d_kernel,
            targets=targets,
            schedule_factory=_transpose_sched,
            fallback_order=("c",),
            max_cache_entries=max_cache_entries,
            name="volumential_transpose_2d",
        ),
    }


def _build_fallback_bundle(
    bundle: str,
    *,
    mode: Literal["dispatch", "numpy"],
) -> FallbackDispatchBundle:
    """Build a pure-Python ``numpy`` or :class:`loopty.DispatchBundle` fallback."""
    spec = get_aot_kernel_group(bundle)
    schedules = spec.build_kernels("c")
    handles: dict[str, _FallbackKernelHandle] = {}
    for kname, sched in schedules.items():
        term = getattr(sched, "term", None)
        if mode == "dispatch":
            db = make_kernel_dispatch_bundle(
                sched,
                targets=("c",),
                fallback_order=("c",),
                name=kname,
            )
            handles[kname] = _FallbackKernelHandle(
                kname,
                term=term,
                runner=db,
                dispatch_bundle=db,
            )
        else:
            source_kernel = getattr(sched, "source", None)
            if source_kernel is None or not callable(source_kernel):
                raise RuntimeError(
                    f"Kernel {kname!r} in bundle {bundle!r} has no callable "
                    "NumPy reference source"
                )
            handles[kname] = _FallbackKernelHandle(
                kname,
                term=term,
                runner=source_kernel,
                dispatch_bundle=None,
            )
    return FallbackDispatchBundle(bundle, handles, mode=mode)


def load_dispatch_bundle(
    bundle: str = "core",
    *,
    artifact_dir: str | Path | None = None,
    verify_sha256: bool = True,
    isa_override: str | None = None,
    host_isa: Any = None,
    auto_fallback: bool = True,
    fallback_mode: FallbackMode = "auto",
    fallback_cache_dir: str | Path | None = None,
    cache_fallback: bool = True,
    openmp: bool = True,
    opt_level: int = 3,
) -> Any:
    """Load a verified multi-ISA wheel AOT bundle, or cleanly fall back.

    When a wheel ``manifest.json`` is present in *artifact_dir* (or the default
    prebuilt wheel directory), selects the highest compatible CPU ISA via
    CPUID, verifies SHA-256 fail-closed (never falling back on tamper or
    corruption), and ``dlopen``s the matching ``.so`` with zero compiler
    invocations.

    When no prebuilt wheel artifacts exist (pure-Python / sdist / editable
    source installs) and *auto_fallback* is ``True``, falls back cleanly
    according to *fallback_mode*:

    - ``"auto"``: on-demand cached AOT compile if a C99 compiler is present,
      otherwise pure-NumPy reference execution (zero required binaries),
    - ``"aot"``: on-demand cached AOT compile via ``loopty.aot.wheel``,
    - ``"dispatch"``: :class:`loopty.DispatchBundle`-backed lazy C execution,
    - ``"numpy"``: pure-NumPy Loopty ``@kernel`` execution (zero compiler).
    """
    from loopty.aot import AOTError, AOTVerificationError
    from loopty.aot.wheel import WheelAOTManifest, load_wheel_aot_bundle

    if fallback_mode not in ("auto", "aot", "dispatch", "numpy"):
        raise ValueError(
            f"Unsupported fallback_mode {fallback_mode!r}; "
            "expected 'auto', 'aot', 'dispatch', or 'numpy'"
        )

    base_dir = resolve_wheel_aot_dir(artifact_dir)
    manifest_path = base_dir / "manifest.json"
    norm_isa = normalize_isa_name(isa_override) if isa_override is not None else None

    if manifest_path.is_file():
        # Always fail closed on malformed manifests, missing binaries, or SHA-256
        # mismatches, and never silently swallow explicit isa_override errors.
        try:
            wheel_manifest = WheelAOTManifest.load(manifest_path)
        except Exception as exc:
            raise AOTVerificationError(
                f"Malformed wheel AOT manifest at {manifest_path}: {exc}"
            ) from exc

        if bundle in wheel_manifest.bundles:
            try:
                return load_wheel_aot_bundle(
                    base_dir,
                    bundle,
                    fallback_builder=None,
                    verify_sha256=verify_sha256,
                    isa_override=norm_isa,
                    host_isa=host_isa,
                )
            except AOTVerificationError:
                raise
            except AOTError:
                if norm_isa is not None or not auto_fallback:
                    raise
        elif not auto_fallback:
            raise KeyError(
                f"Bundle {bundle!r} not found in wheel AOT manifest "
                f"{manifest_path} (available: {list(wheel_manifest.bundle_names)!r})"
            )
    elif not auto_fallback:
        raise FileNotFoundError(
            f"Precompiled wheel AOT manifest not found at {manifest_path} "
            f"for bundle {bundle!r} (pass auto_fallback=True to fall back)"
        )

    eff_mode: Literal["aot", "dispatch", "numpy"]
    if fallback_mode == "auto":
        from volumential._runtime.native_c_backend import find_c_compiler

        eff_mode = "aot" if find_c_compiler() is not None else "numpy"
    else:
        eff_mode = fallback_mode

    if eff_mode == "aot":
        cache_dir = (
            Path(fallback_cache_dir)
            if fallback_cache_dir is not None
            else private_native_cache_dir("wheel_aot_fallback")
        )
        return load_wheel_aot_bundle(
            base_dir,
            bundle,
            fallback_builder=lambda: build_bundle_spec(
                bundle,
                openmp=openmp,
                opt_level=opt_level,
            ),
            verify_sha256=verify_sha256,
            isa_override=norm_isa,
            host_isa=host_isa,
            cache_fallback=cache_fallback,
            fallback_cache_dir=cache_dir,
        )

    return _build_fallback_bundle(bundle, mode=eff_mode)


__all__ = [
    "DEFAULT_WHEEL_AOT_SUBPATH",
    "ISA_ALIAS_MAP",
    "FallbackDispatchBundle",
    "FallbackMode",
    "build_bundle_spec",
    "build_wheel_aot_artifacts",
    "core_kernel_dispatch_bundles",
    "load_dispatch_bundle",
    "make_kernel_dispatch_bundle",
    "normalize_isa_name",
    "normalize_isa_targets",
    "resolve_wheel_aot_dir",
    "select_runtime_isa",
    "verify_wheel_manifest",
]
