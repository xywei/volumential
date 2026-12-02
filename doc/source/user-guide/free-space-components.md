# Free-space kernel components

Use `volumential.free_space_kernels` to construct a scalar kernel for each
Cartesian component of a free-space operator. Component indices start at zero.
The displacement points from source to target. Sum over the source component
to assemble a vector field.

| Operator | Dimensions | Component constructors |
|---|---|---|
| Stokes flow | 2, 3 | `stokes_velocity(dim,i,j,mu=...)`, `stokes_pressure(dim,j)`, `stokes_stress(dim,i,j,k)` |
| Isotropic linear elasticity | 2 (plane strain), 3 | `kelvin_displacement(dim,i,j,lame_lambda=...,mu=...)`, `kelvin_stress(dim,i,j,k,...)` |
| Biot–Savart | 3 | `biot_savart(i,j)` multiplies current component j, with unit coupling |
| Maxwell vector potential | 3 | `maxwell_vector_potential(i,j,wave_number=...)`, `maxwell_curl(i,j,wave_number=...)` |
| Radial basis | 2, 3 | `radial_basis(dim,family,epsilon=...)`, `sum_of_gaussians(dim,weights,exponents)` |
| Biharmonic Green function | 2, 3 | Table manager kernel name `"Biharmonic"` |

The Stokes and elasticity signs follow Sumpy's fundamental solutions.
For stress component (i,j) induced by force k, contract the second index
with the target normal to obtain traction. Maxwell components use the
complex outgoing Green function exp(ikr)/(4πr) and its first curl. A full
electric-field dyadic would also require the distributional second derivative.
The other constructors produce real kernels.

The radial basis families accept `"gaussian"`, `"multiquadric"`,
`"inverse-multiquadric"`, and `"thin-plate-spline"`. For a Gaussian mixture
the weights can have either sign and each exponent must be positive.

Pass the symbolic object to the table manager and use its representation as
the kernel name so that different material parameters and component indices
have distinct cache entries.

```python
from volumential.free_space_kernels import stokes_velocity

kernel = stokes_velocity(3, 0, 1, mu=1.5)
table, recomputed = manager.get_table(
    dim=3, kernel_type=repr(kernel), q_order=2, source_box_level=0,
    sumpy_knl=kernel, queue=queue,
)
```

The component tests compare both stresses against finite differences of
displacement or velocity, the Maxwell curl against a differentiated vector
potential, and Biot–Savart against direct cross products. End-to-end FMM
convergence, near-field table convergence and timings require separate
measurements for each kernel and backend.

Two manufactured boundary solutions check the 2D operators independently.
On the unit disk, the biharmonic Green identity recovers a cubic polynomial
from its boundary values and derivatives. Elastic reciprocity recovers an
affine displacement from independently prescribed displacement and traction.
Additional physical references are the axial field of a circular current
loop and velocity and pressure from a random cloud of 3D point forces.
