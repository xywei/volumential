# Choosing a wrangler

{doc}`volume-fmm-workflow` describes the two far-field backends;
this page says which one to pick. Nothing here changes a default: every
default is what it was. Most of them are sumpy — the library builds
`FPNDExpansionWrangler` unless you ask for something else — but not all: `examples/branched_flow_helmholtz2d.py` defaults its
*full* configuration to `fmm_backend="fmmlib"` (its smoke configuration stays
on sumpy), so that example needs the `fmmlib` extra unless you pass
`--fmm-backend sumpy`. Check the driver rather than assuming. It exists because the right choice depends on the
kernel, the dimension *and* the device class, and the penalty for getting it
wrong is an order of magnitude rather than a few percent.

## The short version

```{figure} ../gallery/wrangler-and-table-decision.svg
:alt: Two-lane decision flowchart. Top lane picks target-grouped Duffy with SQLite v5.0 for scale-invariant kernels versus fast separable windowed RKE with unit-box caching for Helmholtz and Yukawa. Bottom lane picks Sumpy or FMMLib for the far field, both feeding portable Loopty 0.8 canonical-orbit List 1 evaluation on CPU or GPU.
:width: 100%

Schematic, not computed output: near-field table assembly, far-field wrangler
choice, and Loopty List 1 runtime evaluation.
```

For most applications, select the backend directly via
`VolumePotentialSource(..., backend="auto" | "sumpy" | "fmmlib" | "flatiron" | "dmk" | "box_dmk" | "flatiron_pdmk" | "flatiron_bdmk")`
({doc}`pytential-interop`) or, at the low-level driver layer, via
{func}`~volumential.fmm.driver.make_volume_fmm_wrangler`.

**Before reading the table: FMMLib requires a tree whose sources and targets
coincide**, whatever the kernel or dimension. `_compute_box_local_ids` raises
`ValueError` in the List 1 stage otherwise, and only a sumpy wrangler gets
`drive_volume_fmm`'s automatic source-only solve and interpolation onto a
distinct target array. Every "FMMLib" cell below therefore reads "sumpy" for
a distinct-target traversal; see the caveats. **Both backends consume
identical near-field tables** — including parameterized Helmholtz and Yukawa
tables (see {doc}`windowed-rke-tables`).

| kernel and dimension | CPU OpenCL device | fp64 GPU |
| --- | --- | --- |
| 3D Helmholtz, high order | **FMMLib**, with an OpenMP `pyfmmlib` | **sumpy** |
| 3D Laplace | either; measure | **sumpy** |
| 2D Laplace and 2D Helmholtz | either; measure | **sumpy** |
| Yukawa, 2D or 3D | **sumpy** (FMMLib has no Yukawa) | **sumpy** |
| any kernel sumpy can differentiate but `pyfmmlib` does not implement | sumpy — it is the only option | **sumpy** |

List 1 applies whatever near-field table it is given, unchanged; for
parameterized kernels (Helmholtz and Yukawa), get one table per level from
the table manager (see {doc}`windowed-rke-tables` and {doc}`table-build-routing`).

On both CPU and GPU devices, both wranglers evaluate List 1 via the
device-resident Loopty canonical-orbit evaluator
({mod}`volumential.tables.list1`), which unpacks only the distinct
canonical orbits into compact device matrices and executes target-centric CSR
accumulation entirely on device (private length-$N_q$ staging windows on CPU;
count-free ragged CSR on GPU).

The GPU column is sumpy everywhere for one reason: `pyfmmlib` is host
Fortran, so choosing FMMLib on a GPU host moves the **far field** back onto
the CPU and forfeits the acceleration that made the GPU worth selecting. The
near-field *kernel* is the same either way — both wranglers apply the table
through {mod}`volumential.tables.list1` — but the FMMLib path
does not keep sumpy's device residency around it: `drive_volume_fmm` brings
the traversal and sources to the host for that wrangler, and each near-field
call then uploads its inputs and downloads its result. Treat that as a
shared kernel, not a shared end-to-end speedup; the 18 to 27x below is a
sumpy-path measurement and the hybrid has not been measured.

`FPNDFMMLibExpansionWrangler` covers 2D and 3D Laplace and Helmholtz and
nothing else. Everywhere it does not reach, the question does not arise. The
dimension limits are not the same on both sides: the near-field Duffy builder
supports dimensions 1 to 3 (the 1D table path exists and is tested), so a 1D
problem with a sumpy-compatible kernel runs through the sumpy wrangler with
FMMLib simply unavailable, while above 3D neither wrangler has a near-field
table to apply.

## Why 3D Helmholtz on a CPU device is the case that matters

A 3D Helmholtz evaluator solve at FMM order 23 spends essentially all of its
time in one stage. Measured on a 2013-class 40-thread CPU under PoCL, with the
OpenCL queue synchronized at every phase boundary — 3D, source order 3, 5
levels, 110,592 targets, wave number 32, FMM order 23, an assembled windowed
near-field table:

| phase | s | share |
| --- | --- | --- |
| form_multipoles | 0.12 | 0.06 % |
| coarsen_multipoles | 0.05 | 0.02 % |
| near-field table apply | 1.66 | 0.78 % |
| **multipole_to_local** | **210.61** | **99.05 %** |
| eval_multipoles + form_locals + refine_locals + eval_locals | 0.18 | 0.09 % |

sumpy's default expansion for `HelmholtzKernel(3)` at that order is the
linear-PDE-conforming volume Taylor expansion with `VolumeTaylorM2LWithFFT`:
6,627 complex translation-class entries per box over 640,584 list-2 pairs.
Inside the stage the forward FFT costs 34.5 s, the pointwise translation
92.7 s and the inverse FFT 87.0 s. Those three come from a separate,
finer-grained instrumentation of the same configuration, not from a
decomposition of the 210.61 s above — which is why they sum to slightly more
— so read them as proportions, not as a budget that has to add up. With `pyvkfft` unavailable the FFT is loopy's
fallback, roughly 7.6 times the arithmetic of a real FFT — and on PoCL 7 that
is not a choice, because it miscompiles VkFFT
([pocl/pocl#2069](https://github.com/pocl/pocl/issues/2069)).

The same geometry, table and order through `FPNDFMMLibExpansionWrangler`, whose
rotation-based M2L does roughly twenty times less total work:

| far field | `pyfmmlib` | OpenMP threads | M2L (s) | warm solve (s) |
| --- | --- | --- | --- | --- |
| sumpy/loopy on PoCL | – | – | 210.6 | 217.3 |
| FMMLib rotation M2L | 2024.1.1 wheel, no OpenMP | 8, inert | 317.5 | 312.4 |
| FMMLib rotation M2L | OpenMP build, 1 thread | 1 | 300.1 | 310.5 |
| **FMMLib rotation M2L** | **OpenMP build** | **30** | **17.3–17.9** | **23.5–24.2** |

The two columns are **not a decomposition of one another**: the M2L column
comes from the phase profiler, which synchronizes the OpenCL queue at every
stage boundary, and the warm-solve column from unprofiled repeats of the same
configuration. That is why the no-OpenMP row's M2L slightly exceeds its own
solve — different runs, different instrumentation — and why neither column
should be subtracted from the other.

That is **9.1x on the same hardware**, and it is entirely a threading result:
the serial FMMLib far field is *slower* than the sumpy one. The `_imany`
routines scale about 17x from 1 to 30 threads, but only once `pyfmmlib`
actually carries OpenMP, which the PyPI `2024.1.1` wheel does not and
`2026.1`, the release whose commit the `fmmlib` extra pins and builds, does.

Those middle rows are both the same thing — a **serial** rotation M2L — and
there are two ways to get one, which the same numbers cannot tell apart:

- **The build has no OpenMP.** `OMP_NUM_THREADS` is then inert, as in the
  317.5 s row, where it was set to 8. Only the `ldd`/`otool` check on
  `_internal*.so` sees this — look for *an* OpenMP runtime, whichever the
  compiler linked: `libgomp` for GCC, `libomp` for Clang, `libiomp` for
  Intel. The name follows the compiler, not the operating system, so a Linux
  build compiled with Clang correctly shows `libomp`. It is what
  {doc}`../getting-started/installation` means by "verify the build before
  trusting any FMMLib timing".
- **The build has OpenMP and you asked for one thread**, as in the 300.1 s
  row. That build passes the `ldd`/`otool` check, so a slow run is *not*
  evidence of a bad build; check the thread count you actually set as well.

A second, *independent* build property costs you a different stage and must
not be confused with it:

- **The batched `{l,h}{2,3}dformmp_imany` wrappers are missing.** Only
  `FPNDFMMLibExpansionWrangler.form_multipoles` consults
  `_get_batched_formmp_routine()`, so their absence selects the serial
  per-box **P2M** path and leaves M2L alone — an OpenMP build without them
  still gets the parallel M2L above. Check by importing all four wrappers,
  as the installation page shows: the backend picks one from the equation
  and the dimension, so a successful 3D Laplace import does not rule out a
  2D or Helmholtz fallback. That check covers **charge sources only**:
  `_get_batched_formmp_routine()` returns `None` up front when
  `use_dipoles` is set, which a `DirectionalSourceDerivative` configuration
  supplying `dipole_vec` does. A dipole run then always enters the
  inherited `form_multipoles`, which asks `pyfmmlib` for the batched dipole
  wrapper `<eqn><dim>dformmp_dp_imany` and falls back to the per-box routine
  only when that symbol is missing — so a dipole run may still batch, but
  through a fifth wrapper the four imports above say nothing about. Import
  the `_dp_imany` wrapper for your equation and dimension as well before
  reading a dipole P2M time.

None of these announces itself, so a mis-provisioned environment is correct,
slow, and indistinguishable from a correct one except by timing. Before
trusting any FMMLib number, check the OpenMP runtime, the thread count in
force, the four charge-wrapper imports and, for a dipole run, the
`_dp_imany` wrapper as well — and read a 300-second M2L as serial
execution from one of the first two, never as the wrapper condition, which
is a different stage.

## On a GPU the question goes away

The same solve on a current data-centre GPU, on the fp64 CUDA device class and
with no code change, runs the sumpy path's warm Helmholtz solve in 1.5 s
against 214 s on that CPU (139x), and a Yukawa order-12 solve in 0.40 s against
38 s (96x); the near-field table apply gains 18 to 27x. Results agree with the
committed CPU row to 2e-6 relative, and the solve's peak device memory is about
57 GB, so the problem size and the card have to be matched deliberately.

The FFT-based M2L is therefore **not** a bottleneck on a GPU, and there is no
reason to move a GPU run to FMMLib: its far-field stages are host Fortran, so
they would take the 139x back off the table. The near-field table apply still
runs on the device under either wrangler — {mod}`volumential.tables.list1`,
which both share — so an FMMLib/GPU run is a hybrid
rather than a run with an idle GPU, but it pays host round trips per
near-field call that the sumpy path does not, and none of the numbers above
were measured on it.

## First solve versus warm solve

Every number above is a *warm* solve. The first solve of a process pays
sumpy's code generation for the expansion kernels, and at order 23 that has
been measured at 884 s — against a 1.5 s warm solve on the GPU. A one-shot run
is therefore mostly code generation: moving one such run to a GPU gained 2.2x
overall, not 139x.

Two consequences:

- For a workload that solves many times, compare wranglers on warm solves,
  never on a process total. Amortize the code generation over many solves,
  or warm the compile cache, before either backend's per-solve speed decides
  anything.
- For a genuine one-shot solve in a fresh environment the process total *is*
  the cost, and it is backend-dependent: the sumpy path pays the expansion
  code generation (the 884 s above) while FMMLib's far field is precompiled
  host Fortran with no such step. Compare cold totals as well as warm solves
  for that workload; FMMLib can win a one-shot 3D Helmholtz solve on a CPU
  host even where the sumpy warm solve is the faster of the two.

What a comparison of the two backends has to record before it is worth
quoting — the resolved device, the revision, the parameters, and first-call
seconds kept apart from warm ones — is {doc}`../benchmarks/index`. Read that
page before quoting any seconds of your own. Seconds from different device or
CPU classes never belong in one table whatever produced them.

## Caveats before switching a 3D Helmholtz run to FMMLib

- **Identical windowed RKE tables on both backends.** Preassembled windowed
  Helmholtz tables from {doc}`windowed-rke-tables` work identically on both
  `FPNDSumpyExpansionWrangler` and `FPNDFMMLibExpansionWrangler`, so switching
  wranglers requires no table rebuild.
- **The backends do not agree to roundoff.** Rotation M2L and volume-Taylor
  M2L agree to about 6.2e-8 relative on the solve above — both give
  1.0760894e-4 against the manufactured solution — which is far above the
  1e-11-level agreement some committed accuracy rows assert. A gate calibrated
  against one backend has to be re-certified against the other; a switch is
  not accuracy-neutral bookkeeping.
- **The profile changes shape, but M2L still leads it.** Rotation M2L is
  about 12x cheaper here, not negligible: 17.3–17.9 s of a 23.5–24.2 s warm
  solve is still roughly three quarters of it. What changes is that M2M and
  L2L stop being free — they become roughly 19 % of the solve — so a profile
  taken before the switch does not describe the run after it.
- **FMMLib requires a coincident source/target tree.** This is a refusal,
  not a slower path. {func}`volumential.fmm.driver.drive_volume_fmm` runs its
  automatic source-mode solve and interpolation onto a distinct target array
  only for a `FPNDSumpyExpansionWrangler`; an FMMLib wrangler skips that
  branch, reaches the List 1 stage with the traversal as given, and
  `_compute_box_local_ids` raises `ValueError` there because table-based
  near-field evaluation needs `tree.sources_are_targets`. So a
  distinct-target run does not produce a different-but-valid answer — it
  fails mid-solve. To use FMMLib on such a problem, do by hand what
  `drive_volume_fmm` does for a sumpy wrangler: solve on a source-only
  coincident traversal, then call
  {func}`volumential.mesh.interpolation.interpolate_volume_potential` on your
  targets, which accepts an FMMLib wrangler. Matched that way the two
  backends evaluate at the same points and *are* comparable — it is the
  automatic path that is sumpy-only, not the computation.
- **Check the OpenMP build.** Repeated because it is the single most common
  way this measurement is mistaken: without it, FMMLib is slower than sumpy
  here, not faster.

## How to decide for your own case

1. Run the solve twice in one process and compare the *second* one, unless
   the real workload is a single solve in a fresh environment — then the
   process total is the number that matters, and it can favour FMMLib, whose
   far field has no code-generation step. Only *can*: FMMLib is unavailable
   for Yukawa and custom kernels, and where it is available its host far field
   can cost more than the code generation it avoids — on a GPU, or at a Laplace
   or lower-order case where that compilation is small. Compare the cold totals
   for your own case; the measured win above is the high-order 3D Helmholtz CPU
   one. Otherwise never quote a process total without saying so —
   {doc}`../benchmarks/index` is why, and how to report the two calls apart.
2. Name the device class explicitly — an fp64 CPU on PoCL, an fp64 GPU on
   CUDA — or pin `PYOPENCL_CTX` where the code calls `cl.create_some_context`
   (see {doc}`../getting-started/device-selection`). An `auto` rule prefers
   any fp64 GPU it finds and silently changes the cost class between hosts.
3. On a CPU device, set the thread caps you mean (`OMP_NUM_THREADS` for the
   FMMLib far field, `POCL_MAX_PTHREAD_COUNT` for the OpenCL device) and
   record them. An FMMLib comparison at one thread measures nothing.
4. Check that the two backends agree on *your* problem before quoting either,
   at the tolerance your gates assert rather than at the tolerance that looks
   small.

## Accelerating leaf stages with `pde_conforming`

For 2D and 3D Laplace, Helmholtz, Yukawa, Biharmonic, Stokeslet, Stresslet,
Elasticity (Navier--Cauchy), and Brinkmanlet problems (including single- and
multi-kernel axis target/source derivatives, such as 3D Maxwell
curl-of-Helmholtz, plus multi-source-kernel P2M in isolated `form_multipoles`
or in `drive_volume_fmm(..., list1_only=True)` on Sumpy wranglers; default
`list1_only=False` multi-source driver calls raise `NotImplementedError` and
FMMLib wranglers reject multiple source fields) using sumpy's
`LinearPDEConformingVolumeTaylor` expansions, both
{class}`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler` and
{class}`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`
(2D/3D Laplace and Helmholtz, including scalar potentials and
`AxisTargetDerivative` / `ifgrad=True`) enable `pde_conforming="auto"` **by
default** whenever `list1_backend == "auto"` and `quad_order >= 3` in 2D or
`quad_order >= 4` in 3D. At `quad_order = 3` in 3D the default runs the plain
tables, because there the compressed near field's node error was measured at
up to about twice the plain tables' for 3D Laplace at the default degree
({ref}`pde-conforming-accuracy`; other kernels and explicit degrees were not
measured at that order); pass `pde_conforming=True` to compress anyway. You can
also pass `True`, `False`, or a
{class}`~volumential.fmm.pde_conforming.config.PDEConformingConfig` / dict:

```python
from volumential.fmm import (
    FPNDFMMLibExpansionWrangler,
    FPNDSumpyExpansionWrangler,
    PDEConformingConfig,
)

# Enabled automatically by default ("auto"): conforming H_p targets, exact
# parity-blocked P2M/L2P (truncate_l2p=False), and oblique muted-bubble
# elimination on the full q^d source space.
wrangler = FPNDSumpyExpansionWrangler(...)
fmmlib_wrangler = FPNDFMMLibExpansionWrangler(...)

# Opt-in l2-ball source compression for extra List 1 throughput and smaller tables
# on smooth isotropic fields.
wrangler_l2 = FPNDSumpyExpansionWrangler(
    ...,
    pde_conforming=PDEConformingConfig(source_truncation="euclidean"),
)

# Disable to use the uncompressed table + standard P2M/L2P path explicitly.
wrangler_plain = FPNDSumpyExpansionWrangler(..., pde_conforming=False)
```

When active, P2M uses a separable $O(q^{d+1})$ Chebyshev transform and
sparse parity-blocked matvec (probing FMMLib's `formmp` routine once per order
for Laplace or per active source level for Helmholtz), List 1 subtracts an
online local particular solution $u_p$ (evaluated via parity-blocked
$S_{\text{lap}}$ / Neumann series for second- and fourth-order PDEs, including
tensor combinations for Stokeslet, Elasticity, Stresslet, and Brinkmanlet, and
differentiated analytically for derivative targets) and projects active cases
onto sumpy's exact PDE-conforming basis $\mathcal{H}_{p}$, and L2P fuses
directly into the same accumulator (via zero-flop addition for undifferentiated
Sumpy targets, a parity-blocked derivative map $D_k$ for Sumpy derivatives, or
modal projection $D_k = P_{\mathcal{H}} V_{\mathrm{loc}, k}$ with exact
octant-folded tail for FMMLib's spherical/cylindrical local expansions) with a
single octant-folded parity decode back to the $q^d$ nodes. Unsupported kernels
(such as Heat or directional source derivatives), coarse high-frequency boxes
exceeding the local Neumann radius, partial boxes, and non-PDE-conforming
expansions automatically fall back to the standard path. See
{doc}`../design-notes/pde-conforming-fmm` for the mathematical derivation,
muted-bubble compression, and live Loopty 0.8 kernels behind this engine, and
{doc}`../design-notes/loopty-kernels` for the architecture and schedule guide.

## Directional $2d$-cone M2L (`TaylorM2L` and `ExpM2L`), DMK, and Box-DMK

Beyond `sumpy` and `pyfmmlib`, Volumential provides three native {mod}`loopty`
engines that avoid `sumpy`'s per-order symbolic far-field code generation while
running on both OpenCL CPUs and GPUs:

- **`TaylorM2L` (`1D / 2D / 3D`, {mod}`volumential.fmm.taylor_m2l`)**:
  symbolic PDE-compressed Cartesian Taylor $2d$-cone engine using a
  $2^d$-orthant $B_d$ Walsh–Hadamard butterfly `M2M`/`L2L`, degree-block
  Cartesian axis swaps, register-resident `monomial_exp` (1D Yukawa; 2D
  Laplace/Yukawa; 3D Laplace/Yukawa/Biharmonic, with **162×–185× smaller** 3D
  M2L tables than `sumpy` FFT), universal `svd` fallback (Helmholtz, Stokeslet,
  Elasticity, and arbitrary symbolic kernels), cached device-CSR adaptive
  List-3/List-4, and PDE-conforming List 1 coupling.
- **`ExpM2L` (`3D`, {mod}`volumential.fmm.exp_m2l`)**: real spherical-harmonic
  6-cone diagonal exponential M2L reference engine for 3D Laplace and Yukawa
  with CGR99 merge-and-shift, `fp64` / `fp32` / `fp16_mixed` precision tiers,
  and PDE-conforming List 1 coupling.
- **DMK & table-free Box-DMK (`2D / 3D`, {mod}`volumential.dmk`)**:
  table-free Box-DMK is selected via `backend="box_dmk"` on
  {class}`~volumential.source.VolumePotentialSource`, or via
  `backend="vol_box_dmk"` in {mod}`volumential.solvers.mixed_precision`; it
  eliminates the $q^d \times q^d$ List 1 Duffy table completely for 2D/3D
  Laplace and Yukawa.  `VolumePotentialSource(..., backend="dmk")` (and
  {class}`~volumential.dmk.solver.DMKBoxTreeSolver` directly) extends
  multilevel plane-wave sweeps to Helmholtz, Stokes, and 3D dyadic Maxwell.
  Note that the direct {func}`~volumential.dmk.box_dmk.make_box_dmk_solver` and
  {class}`~volumential.dmk.solver.DMKBoxTreeSolver` APIs use `backend=` for CPU
  execution (`"opencl"` or `"loopty-c"`) rather than these volume-source
  selectors.

See {doc}`directional-m2l` for a side-by-side comparison table and regime
selection guide across `TaylorM2L`, `ExpM2L`, `vol_box_dmk`, and `sumpy`, and
{doc}`dmk-solver` for full DMK and Box-DMK workflows.

## Batched multi-RHS solves and mixed-precision FGMRES

When solving for $K$ right-hand sides simultaneously or iterating inside a Krylov
solver for a second-kind volume integral equation, amortizing tree traversals,
table loads, and precision selection matters as much as choosing the wrangler:

- **Batched multi-RHS (`solve_batch` / `drive_native_fmm_batch`)**:
  {class}`~volumential.dmk.solver.DMKBoxTreeSolver` exposes
  {meth}`~volumential.dmk.solver.DMKBoxTreeSolver.solve_batch` (an alias for
  `evaluate_batch`, also dispatched automatically via `__call__`) for
  simultaneous `(K, N)` or `(N, K)` densities across both DMK and table-free
  Box-DMK.  On the native FMM path,
  {func}`~volumential.fmm.native_driver.drive_native_fmm_batch` amortizes
  {class}`~volumential.fmm.native_driver.NativeFMMPlan` traversal metadata,
  PDE-conforming orbit tables, and optional out-of-core Morton chunking across
  all $K$ right-hand sides.
- **Mixed-precision FGMRES and iterative refinement**: for second-kind volume
  integral equations (Lippmann–Schwinger, screened Poisson, variable-coefficient
  Helmholtz), {mod}`volumential.solvers.mixed_precision` pairs an `FP64` outer
  operator with compact `fp32` or `fp16_mixed` inner `vol_box_dmk`, `vol_dmk`,
  or `pde_conforming` preconditioners to reach full 12–14 digit `FP64` accuracy
  in typically 2–5 outer `FP64` applies.  See {doc}`mixed-precision-solvers`.

## Flatiron `fmm2dpy` / `fmm3dpy` and `pydmk` bridges

Install the optional Flatiron packages directly as needed (`pip install fmm2dpy`,
`pip install fmm3dpy`, `pip install finufft`, or Flatiron's `dmk` Python
bindings from source) to drive Volumential's singular volume near-field tables
directly from Flatiron Institute's CPU point-particle libraries:

- **{class}`~volumential.fmm.flatiron.FlatironFMMVolumeSolver`**
  ({func}`~volumential.fmm.flatiron.make_flatiron_fmm_solver`):
  wraps `fmm2dpy` (`lfmm2d`, `hfmm2d`, `bhfmm2d`) and `fmm3dpy` (`lfmm3d`,
  `hfmm3d`, `stfmm3d`) to compute the punctured point-quadrature potential and
  applies a **single fused Loopy canonical-orbit List 1 pass**
  (`M_vol - M_pt_quad`) to replace all List 1 point interactions with
  Volumential's singular volume quadrature. For 2D Biharmonic, `backend=None`
  automatically wraps `fmm2dpy.bhfmm2d` via
  {func}`~volumential.fmm.flatiron.make_bhfmm2d_scalar_adapter`
  (expanding $|\tilde{\mathbf{x}}_i - \tilde{\mathbf{x}}_j|^2$ about the
  bounding-box center into two complex logarithmic `c1` densities with
  `c2 = 0`, verified across two displacements during setup; custom scalar
  `backend=` callables remain accepted too). Note that this adapter requires
  the newer two-channel `(2, N)` / `(nd, 2, N)` `bhfmm2d` API from a
  `flatironinstitute/fmm2d` source build — the legacy PyPI `fmm2dpy 0.0.5`
  wheel expects single-channel `(nd, N)` conjugate-coupled charges and raises
  `NotImplementedError`. For 2D Stokes, the PyPI `fmm2dpy`
  wheel does not export `stfmm2d`, so pass an explicit `backend=` callable (or
  a source build of `fmm2dpy` that exposes `stfmm2d`).
  {func}`~volumential.fmm.flatiron.stokes_near_field_tables` gets the Stokes
  tables it needs from a table manager. Also provides
  {func}`~volumential.fmm.flatiron.make_finufft_smooth_backend` as a
  standalone `finufft` periodic spectral convolution building block (not a
  drop-in free-space `FlatironFMMVolumeSolver` backend).
- **{class}`~volumential.dmk.pydmk_backend.PyDMKParticleSolver`** and
  **{class}`~volumential.dmk.pydmk_backend.PyDMKVolumeSolver`**
  ({func}`~volumential.dmk.pydmk_backend.make_pydmk_volume_solver`,
  {func}`~volumential.dmk.pydmk_backend.compare_with_pydmk`): wrap Flatiron's
  `dmk` / `pydmk` (`pdmk`/`bdmk`) for 2D/3D Laplace, Yukawa, and square-root
  Laplace both as a direct benchmark reference for Volumential's device-resident
  Loopy {class}`~volumential.dmk.solver.DMKBoxTreeSolver` and as a
  List-1-corrected volume solver sharing the same fused Loopy List 1 engine.

## Related

- {doc}`volume-fmm-workflow` — what each wrangler is and what it plugs into.
- {doc}`directional-m2l` — `TaylorM2L` (1D/2D/3D) and `ExpM2L` (3D) $2d$-cone
  diagonal exponential M2L engines.
- {doc}`dmk-solver` — DMK and table-free Box-DMK (`vol_box_dmk`).
- {doc}`mixed-precision-solvers` — mixed-precision FGMRES and iterative
  refinement.
- {doc}`../getting-started/installation` — the OpenMP `pyfmmlib` and its
  verification.
- {doc}`../getting-started/device-selection` — `PYOPENCL_CTX`, device classes,
  Native-C CPU (`backend="loopty-c"`), out-of-core streaming, and thread caps.
- {doc}`../benchmarks/index` — what a promoted measurement must record.
- [#136](https://github.com/xywei/volumential/issues/136) — the measurements
  quoted here.
