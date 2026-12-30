# User guide

How Volumential's volume FMM, DMK, surface BIE, cut-cell, and RCIP solvers fit
together, what each one costs, and how to pick the right engine, precision
tier, and near-field table builder.

```{toctree}
:maxdepth: 1

choosing-a-solver
volume-fmm-workflow
near-field-anatomy
choosing-a-wrangler
engine-selection
near-field-selection
directional-m2l
windowed-rke-tables
unwindowed-rke-tables
identity-tables
nearfield_symmetry
table-build-routing
derivative_support
fractional-laplacian
free-space-components
curved-bodies
dmk-solver
mixed-precision-solvers
pytential-interop
supported-kernels
```

Start with {doc}`choosing-a-solver` for a fast decision matrix covering volume
potentials, surface BIE / cut-cell / corner-RCIP solvers, precision & threading
rules, install profiles, and Loopty kernel authoring conventions. Read
{doc}`volume-fmm-workflow` for the full pipeline from box mesh to potential and
the modules behind each stage, or {doc}`near-field-anatomy` for a visual
walkthrough of Lists 1–4 and adaptive List 4 upsampling.

- {doc}`choosing-a-wrangler` compares the `sumpy`, `pyfmmlib`, Flatiron,
  DMK/Box-DMK, and directional M2L far-field backends alongside PDE-conforming
  acceleration, batched multi-RHS solves, and portable Loopty canonical-orbit
  List 1 evaluation.
- {doc}`engine-selection` provides the deterministic
  {func}`~volumential.fmm.engine_selection.select_far_field_engine` rule and
  canonical {data}`~volumential.fmm.engine_selection.ENGINE_REGISTRY` across
  `production`, `experimental`, and `legacy` far-field engines.
- {doc}`near-field-selection` compares the near-field (List 1) methods, shows how
  to pick one with `near_field`, and gives measured times and memory.
- {doc}`directional-m2l` introduces Volumential's native Loopty $2d$-cone
  diagonal exponential M2L engines: dimension-generic (`1D / 2D / 3D`)
  symbolic PDE-compressed Cartesian Taylor M2L (`TaylorM2L`, with
  `monomial_exp` and universal `svd` modes) and 3D spherical-harmonic
  `ExpM2L`.
- {doc}`windowed-rke-tables` shows how to assemble certified Helmholtz, Yukawa,
  and damped near-field tables via separable windowed RKE channels.
- {doc}`unwindowed-rke-tables` assembles Helmholtz and Yukawa tables from stored
  tables of pure powers of the distance, for boxes on which the parameter is
  moderate.
- {doc}`identity-tables` builds 3D Laplace and 2D Laplace (potential and
  gradient) near-field tables by a dimension-reducing identity, without
  OpenCL, and shows how to register one so that a solve uses it.
- {doc}`nearfield_symmetry` explains hyperoctahedral orbit reduction, compact
  SQLite v5.0 storage, and how {mod}`volumential.tables.list1` evaluates
  canonical tables on CPU and GPU devices.
- {doc}`table-build-routing` covers target-grouped Duffy quadrature routing,
  strict provenance checks, and `DuffyBuildConfig` rules.
- {doc}`derivative_support` documents target, source, and regularized mixed
  derivative tables and wrangler support.
- {doc}`fractional-laplacian` covers the cell-constant fractional Laplacian
  tables and exterior zero-extension normalizer.
- {doc}`curved-bodies` extends a source that is known only inside a curved 3D
  body to the box mesh, with a flag on every box that is not trusted.
- {doc}`dmk-solver` introduces Dual-Space Multilevel Kernel-Splitting (DMK),
  table-free Box-DMK, and optional Flatiron `dmk` / `BoxDMK` bridges across
  Laplace, Yukawa, Stokes, Helmholtz, and 3D Maxwell.
- {doc}`mixed-precision-solvers` shows how to solve second-kind volume integral
  equations to full `FP64` accuracy using mixed-precision Flexible GMRES
  (FGMRES) and iterative refinement with `fp32` / `fp16_mixed` inner DMK or
  PDE-conforming FMM preconditioners.
- {doc}`pytential-interop` explains how to use
  {class}`~volumential.source.VolumePotentialSource`,
  {func}`~volumential.source.V`,
  {meth}`~volumential.source.VolumePotentialSource.interpolate`, and generic
  `sumpy` kernels inside {mod}`pytential` expressions and coupled
  volume–boundary integral equations.
- {doc}`supported-kernels` consolidates the supported kernel matrix and CI
  validation tiers in one place.
