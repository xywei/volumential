---
# Two consumers, two keys. Keep the landing-page summary explicit rather than
# deriving it from whichever visual/prose block happens to lead the doctree.
# ``html_meta`` is the ordinary search-engine description; the top-level key
# supplies the OpenGraph description used by link unfurls.
"og:description": >-
  Volumential evaluates 2D and 3D volume potentials over box-shaped domains
  with Fast Multipole (FMM) and Dual-Space Multilevel Kernel-Splitting (DMK)
  solvers, integrated with Pytential.
myst:
  html_meta:
    description: >-
      Volumential evaluates 2D and 3D volume potentials over box-shaped domains
      with Fast Multipole (FMM) and Dual-Space Multilevel Kernel-Splitting (DMK)
      solvers, integrated with Pytential.
---

# Volumential

Volumential evaluates volume potentials, integrals of a kernel against a
source density over a box, with the Fast Multipole Method. This is what the
first example computes.

```{figure} gallery/laplace2d/laplace2d_overview.svg
:alt: Four panels over the square: the source, the computed potential, the Gaussian reference, which looks identical, and the pointwise error on a logarithmic scale, at most about 8e-11.
:width: 100%

Computed by `examples/laplace2d.py` at full settings (quadrature order 9,
6 mesh levels, multipole order 20, 82944 quadrature nodes): the source
$f = -\Delta u$, the computed potential $u_h$, the whole-space reference
$u = e^{-160 \lVert \boldsymbol{x} \rVert^2}$, and $|u_h - u|$, whose maximum
over the nodes the example printed as `Error = 8.410442587858608e-11`.
Regenerate with
`python doc/tools/render_gallery.py laplace2d --pyopencl-ctx portable:0 --full`.
```

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} {octicon}`rocket` Run the first example
:link: getting-started/first-volume-potential
:link-type: doc

Reproduce the figure above and evaluate a 2D Laplace volume potential in
fifteen lines with `VolumePotentialSource` and `V`.
:::

:::{grid-item-card} {octicon}`image` Browse the gallery
:link: examples/gallery
:link-type: doc

Computed figures from the maintained examples, in two and three dimensions,
each with the settings and the command that produced it.
:::

::::

The name is short for VOLUME poteNTIAL. For a kernel $G$ and a source density
$f$ on a box-shaped domain $\Omega$, Volumential evaluates

$$
u(\boldsymbol{x}) = \int_{\Omega} G(\boldsymbol{x}, \boldsymbol{y})\,
f(\boldsymbol{y}) \, \mathrm{d}\boldsymbol{y}.
$$

The library is **pure-CPU-first and PyPI-installable** (`pip install volumential`
with `loopty>=0.22.0` and `lanky>=0.19.0`, zero OpenCL setup required), with
optional Inducer GPU/OpenCL and symbolic BIE extras (`[gpu]`, `[bie]`,
`[inducer]`) and `[fmmlib]`. It provides complementary volume- and
surface-potential engines behind both standalone native APIs and a unified
symbolic {mod}`pytential` interface
({class}`~volumential.source.VolumePotentialSource` and
{func}`~volumential.source.V`):

- **Directional $2d$-cone M2L & Volume FMM (`TaylorM2L`, `ExpM2L`, `fpnd`)**:
  native single-`cc` `StageBundle` Loopty CPU/GPU engines with PDE-conforming
  leaf acceleration and hyperoctahedrally symmetry-reduced List 1 tables
  (including dimension-reducing identity tables up to `max_q_order=24`), plus
  optional `sumpy`, `pyfmmlib`, and Flatiron `fmm2dpy`/`fmm3dpy` far fields.
- **Dual-Space Multilevel Kernel-Splitting (DMK)**: boxtree-native CPU/GPU DMK
  (`backend="dmk"`), table-free Box-DMK (`backend="box_dmk"`), and optional
  Flatiron `dmk` and `@loopty.foreign`-bound `BoxDMK` bridges.
- **Surface BIE, Octree BIE Multigrid (OMG), Cut-Cell & RCIP**:
  coarse-mesh-free $O(N)$ Octree BIE Multigrid, high-order curved cut-cell
  local-fit (`mode="normal_hybrid"`, order-adaptive `tol`, pickle-free
  `save_geometry`/`load_geometry`), Fast BBQ, Universal Target-Specific $O(p)$,
  and 2D/3D recursive RCIP.

Supported kernels include Laplace, Helmholtz (real or complex damped
wavenumber), Yukawa, Biharmonic, Stokes, Kelvin (elasticity), Biot–Savart, Maxwell,
2D Cahn–Hilliard, RBFs, and the fractional Laplacian (plus arbitrary `sumpy`
kernels via `VolumePotentialSource`), with potential and derivative outputs on
uniform and 2:1-balanced adaptive trees in 2D and 3D.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} {octicon}`rocket` Getting started
:link: getting-started/index
:link-type: doc

Install the stack, evaluate a first volume potential, and pick the OpenCL
device you meant to use.
:::

:::{grid-item-card} {octicon}`beaker` Examples
:link: examples/index
:link-type: doc

Run commands, smoke modes, cost classes, caches and device behavior for
every maintained program and notebook; the gallery above is the visual map.
:::

:::{grid-item-card} {octicon}`book` User guide
:link: user-guide/index
:link-type: doc

Pytential interop, DMK & Box-DMK solvers, the volume-FMM workflow, choosing a
wrangler, windowed RKE tables, orbit symmetry, derivatives, and supported
kernels.
:::

:::{grid-item-card} {octicon}`light-bulb` Design notes & Loopty kernels
:link: design-notes/index
:link-type: doc

Core computations documented alongside their live, statically checked
`loopty` `@kernel` definitions: 6-layer acyclic architecture, single-`cc`
`StageBundle` compilation, PDE-conforming FMM & muted-bubble compression,
ORBIT canonicalization, and windowed singular channels.
:::

:::{grid-item-card} {octicon}`cpu` PDE-conforming FMM
:link: design-notes/pde-conforming-fmm
:link-type: doc

How local particular-solution splitting, muted-bubble stripping ($O(q^6) \to
O(q^4)$ in 3D), $2^d$-way parity blocking, and fused L2P accelerate volume FMM
leaf stages.
:::

:::{grid-item-card} {octicon}`graph` Benchmarks and reproducibility
:link: benchmarks/index
:link-type: doc

What a measurement of this library has to record to be worth quoting: the
resolved device, the revision, the parameters, first call versus warm.
:::

:::{grid-item-card} {octicon}`code` API reference
:link: api/index
:link-type: doc

One generated page per module, with a map from the pieces of the volume FMM
to the module that owns them.
:::

:::{grid-item-card} {octicon}`tools` Development
:link: development/index
:link-type: doc

Contributing, the test tiers and their markers, CI and the review bots, and
release and versioning.
:::

::::

## Where to start

- Never run Volumential before: {doc}`getting-started/installation`, then
  {doc}`getting-started/first-volume-potential`.
- Picking a solver, precision mode, threading setup, or install extra:
  {doc}`user-guide/choosing-a-solver`.
- Looking for a program close to your problem: {doc}`examples/gallery`, then
  {doc}`examples/index` for run/cost/cache details.
- Want to understand the machinery: {doc}`user-guide/volume-fmm-workflow`,
  {doc}`design-notes/loopty-kernels`, and {doc}`design-notes/pde-conforming-fmm`.
- Chasing a slow or wrong table: {doc}`user-guide/table-build-routing` and
  {doc}`user-guide/nearfield_symmetry`.
- Measuring, or quoting a measurement: {doc}`benchmarks/index`.

```{toctree}
:hidden:
:maxdepth: 2

getting-started/index
examples/index
user-guide/index
api/index
design-notes/index
Benchmarks <benchmarks/index>
development/index
changelog
```
