# Volumential Agent Guidelines

## Kernel Authoring (`idiomatic-loopty`)

1. **Load the `idiomatic-loopty` skill first** before writing, optimizing, or
   refactoring any numerical kernel in `volumential/`.
2. **Use idiomatic Loopty `@kernel` + checked `Schedule`** for all new
   numerical kernels:
   - Use public Loopty `>=0.18.1` scheduling APIs (e.g., `sched.loop(name)` —
     never reach into private `_handle_of` or internal `Schedule` fields).
   - Design kernels to be **dimension-generic (1D–3D)**, **precision-generic
     (`float32`/`float64`/`complex64`/`complex128`)**, and **multi-target
     (`c`/`opencl`/`wasm`)** wherever the math permits.
   - Register every new `@kernel` module in
     `test/test_architecture_and_loopty.py` and verify **0 `REFUTED`**
     obligations under `IslOracle`.
   - Use `Fin.loop(const)` or symbolic `dims(...)` for loop bounds (never
     `for i in Fin[const]:` which unrolls at trace time), place unit-stride
     axes innermost, and use `Schedule.split_complex()` for complex dtypes.
3. **Escalate compiler friction via the `loopty-contributor` skill**
   (`loopty skill --contributor` / `~/.gemini/config/skills/loopty-contributor/SKILL.md`)
   whenever you encounter an unexpected Loopty refusal, codegen/bounds issue,
   performance cliff, or missing general compiler primitive.

## Native C / AOT Policy (No Ad-Hoc Harnesses)

1. **Never add new ad-hoc raw `gcc`/`clang` subprocess calls or `ctypes.CDLL`
   harnesses** anywhere under `volumential/`:
   - All native/WASM code generation goes through `volumential/_native/`
     (unified `loopty.aot` dual-mode `.so`/`.wasm` builder and loader with
     SHA-256 `manifest.json` verification) and
     `volumential/_runtime/native_c_backend.py` (Loopty native-C backend).
   - `volumential/_runtime/native_compile.py` provides only Layer-0 private
     `0o700` cache directories, neutral ISA fingerprinting, and verified AOT
     loader bridges (zero compiler subprocesses or `ctypes.CDLL`).
2. A CI ratchet test in `test/test_architecture_and_loopty.py` locks the exact
   allowlist of legacy native-C modules. Removing a module from that allowlist
   is encouraged; adding any new file to it is forbidden.
3. Pure algorithmic C99 helpers that genuinely fall outside Loopty's polyhedral
   model (e.g., radix/Morton sort or Stockham FFT) must be bundled through
   `volumential._native.build_external_c_aot_library` (`loopty.aot`
   `AOTExternalCModule`), which records `"external-c-unverified"` provenance
   and SHA-256 hashes in `manifest.json`.

## Architecture, Packaging, and Docs

- Respect strict acyclic layering (`_LAYER_MAP` in
  `test/test_architecture_and_loopty.py`). Keep `volumential/_runtime` and
  `volumential/_native` at Layer 0 with lazy optional imports so core stays
  PyPI-clean (`test/test_packaging_core_minimal.py`).
- Maintain 100% public docstring coverage (`interrogate`), zero Sphinx
  `-W --keep-going -n` warnings, and clean `ruff` / `basedpyright` checks.
