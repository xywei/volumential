# Mixed-precision FGMRES and iterative refinement

Second-kind volume integral equations such as Lippmann–Schwinger, screened
Poisson, and variable-coefficient Helmholtz problems,

$$
\bigl(I + \operatorname{diag}(c)\,K\bigr)\sigma = f
\qquad\text{or}\qquad
\bigl(I + K\operatorname{diag}(c)\bigr)u = f,
$$

typically require 15–60 Krylov iterations when solved directly with pure
`FP64` GMRES.  Because Volumential's precision-adaptive DMK and PDE-conforming
FMM evaluators support compact, fast `fp32` (5–6 digits) and `fp16_mixed`
(3–4 digits) operators alongside exact `fp64` operators, {mod}`volumential.solvers`
accelerates integral-equation solves to **full 12–14 digit `FP64` accuracy**
while reducing the number of expensive `FP64` volume-potential applies to
typically **2–5 outer iterations**.

## Algorithms

{mod}`volumential.solvers.mixed_precision` provides four composable building
blocks (all lazily re-exported at top level from {mod}`volumential`):

- {func}`~volumential.solvers.mixed_precision.fgmres` — right-preconditioned
  Flexible GMRES (Saad 1993) with DGKS-reorthogonalized Modified Gram–Schmidt
  ($< 10^{-14}$ basis orthogonality), complex-safe unitary Givens rotations,
  restart-free or restarted subspaces, and zero-copy support for both
  {class}`numpy.ndarray` host vectors and GPU-resident
  {class}`pyopencl.array.Array` Krylov bases.
- {func}`~volumential.solvers.mixed_precision.mixed_precision_fgmres` —
  `FP64` outer FGMRES preconditioned by fast inner `fp32` or `fp16_mixed`
  GMRES (or a 2-tier cascade `fp16_mixed -> fp32 -> fp64` within a single
  Krylov subspace).
- {func}`~volumential.solvers.mixed_precision.mixed_precision_iterative_refinement` —
  `FP64` outer defect correction with unit-norm residual scaling, safeguarded
  step acceptance, and automatic precision escalation on stagnation or
  overflow.
- {func}`~volumential.solvers.mixed_precision.solve_volume_ie_mixed_precision` —
  high-level driver that builds paired `FP64` and `FP32`/`FP16-mixed`
  operators on the **same** {class}`boxtree.Tree` geometry (`vol_box_dmk`,
  `vol_dmk`, `dmk`, or `pde_conforming` native FMM) and returns a structured
  {class}`~volumential.solvers.mixed_precision.MixedPrecisionSolveResult`.

### Key numerical safeguards

1. **Unit-norm inner residual scaling**: before casting any outer residual
   $r_k$ to `fp32` or `fp16_mixed`, the solver normalizes
   $\hat{r}_k = r_k / \|r_k\|_2$ (so $\|\hat{r}_k\|_2 = 1$) and rescales the
   inner update by $\|r_k\|_2$ in `FP64`.  This prevents narrow-precision
   underflow even when $\|r_k\|_2 \approx 10^{-11}$.
2. **Gap-aware adaptive inner tolerance (`inner_tol_schedule="adaptive"`)**:
   selects $\tau_j = \operatorname{clamp}(0.1\,\text{rtol} / \rho_j,\;
   \tau_{\min},\; \tau_{\max})$, extracting full digits per outer step early
   on while automatically relaxing on the final finishing step to avoid
   oversolving.  `"eisenstat_walker"` and `"fixed"` schedules are also
   available.
3. **Automatic escalation**: if an `fp16_mixed` (or `fp32`) inner solve
   stagnates, triggers a dynamic-range guard, or produces a non-finite update,
   the solver automatically promotes to the next available tier
   (`fp16_mixed -> fp32 -> fp64`) and records the event in
   `result.escalations`.
4. **Device-resident Krylov bases**: passing a {class}`pyopencl.array.Array`
   right-hand side (or `device_resident=True`) keeps all Arnoldi vectors
   $V_j, Z_j$ on the OpenCL device so only tiny scalar Hessenberg entries
   cross the host–device bus.

## Quickstart: 3D Lippmann–Schwinger with `vol_box_dmk`

```python
import numpy as np
import pyopencl as cl
import pyopencl.array as cla

from volumential import create_fp64_context, solve_volume_ie_mixed_precision
from volumential.dmk import YukawaDMKKernel
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info

ctx = create_fp64_context()
queue = cl.CommandQueue(ctx)

q_order, n_levels = 4, 3
mesh = MeshGen3D(q_order=q_order, nlevels=n_levels, a=-0.5, b=0.5, queue=queue)
pts = mesh.get_q_points()
_, _, tree, trav = build_geometry_info(ctx, queue, 3, q_order, mesh)

r2 = np.sum(pts * pts, axis=1)
contrast = 80.0 * (1.0 + 0.5 * np.cos(6.0 * pts[:, 0])) * np.exp(-4.0 * r2)
rhs_dev = cla.to_device(queue, np.exp(-15.0 * r2).astype(np.float64))

result = solve_volume_ie_mixed_precision(
    queue,
    tree,
    YukawaDMKKernel(3, lam=1.5),
    rhs_dev,
    contrast,
    trav=trav,
    backend="vol_box_dmk",
    method="fgmres",
    inner_precision="fp32",  # or "fp16_mixed" or "cascade"
    rtol=1e-12,
    q_order=q_order,
    device_resident=True,
)
print(result.summary())
```

## Using custom operators directly

For arbitrary operator pairs `(A_fp64, A_low)`—including multi-tier cascades
`{"fp16_mixed": A16, "fp32": A32}`—call
{func}`~volumential.solvers.mixed_precision.mixed_precision_fgmres` or
{func}`~volumential.solvers.mixed_precision.mixed_precision_iterative_refinement`
directly:

```python
from volumential import mixed_precision_fgmres

res = mixed_precision_fgmres(
    A_fp64,
    {"fp16_mixed": A_fp16, "fp32": A_fp32},
    rhs,
    rtol=1e-12,
    inner_tol_schedule="adaptive",
)
telemetry = res.to_dict()  # JSON-serializable summary
```
