# SPDX-License-Identifier: MIT
"""3D volume potential of a source that is known only inside a curved body.

The source ``f = cos(k . x)`` is given at the box nodes inside a ball and
nowhere else: the other entries are NaN.
``volumential.extensions.SourceExtension3D`` extends it to the boxes that the
boundary cuts and to a layer around the body. The volume solver then gives ``u``
with ``-Laplacian(u) = f`` in the body.

``u`` minus the known solution ``f / |k|^2`` is harmonic in the body. So its mean
over a sphere in the body must be its value at the centre, whatever the
extension does outside. The program prints how well this holds.

Set ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a quick run.
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np
from numpy.polynomial.legendre import leggauss

from sumpy.kernel import LaplaceKernel

from volumential import create_array_context
from volumential.extensions import CurvedBody, SourceExtension3D
from volumential.fmm.exp_m2l import make_exp_m2l_solver
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all
from volumential.mesh.meshgen import MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree
from volumential.tables.identity import build_identity_table


logger = logging.getLogger(__name__)

WAVE = np.array([2.0, -1.5, 1.0])


def ball_distance(x: np.ndarray) -> np.ndarray:
    """Signed distance to a ball, negative inside."""
    return np.linalg.norm(x, axis=1) - 0.7


def source(x: np.ndarray) -> np.ndarray:
    return np.cos(x @ WAVE)


def exact_solution(x: np.ndarray) -> np.ndarray:
    return np.cos(x @ WAVE) / (WAVE @ WAVE)


def sphere_rule(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and weights of a mean over the unit sphere, exact to degree 2n-1."""
    z, w = leggauss(n)
    angle = np.pi * (np.arange(2 * n) + 0.5) / n
    r = np.sqrt(1 - z * z)[:, None]
    x = np.stack([r * np.cos(angle), r * np.sin(angle), z[:, None] + 0 * angle], -1)
    return x.reshape(-1, 3), np.repeat(w / (4 * n), 2 * n)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    smoke = os.environ.get("VOLUMENTIAL_EXAMPLE_SMOKE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    q_order = 8
    n_levels = 4 if smoke else 5  # 8^3 or 16^3 boxes
    actx = create_array_context()
    mesh = MeshGen3D(q_order, n_levels, a=-1.0, b=1.0, queue=actx.queue)
    nodes = np.asarray(mesh.get_q_points())

    # 1. the geometry, once for all sources
    body = CurvedBody.from_signed_distance(ball_distance)
    t0 = time.perf_counter()
    extension = SourceExtension3D(nodes, body, workers=4)
    logger.info(
        "set-up: %d inner, %d cut and %d layer boxes in %.1f s",
        len(extension.inner_boxes),
        len(extension.cut_boxes),
        len(extension.layer_boxes),
        time.perf_counter() - t0,
    )

    # 2. one source, known inside the body only
    f = np.full(len(nodes), np.nan)
    inside = extension.needed
    f[inside] = source(nodes[inside])
    extended = extension.extend(f)
    logger.info("trusted on all boxes: %s", extended.ok)

    # 3. the volume solver takes the extended density as any other density
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, nodes)
    table, _ = build_identity_table(3, "Laplace", q_order, root_extent=2.0)
    solver = make_exp_m2l_solver(
        actx.queue,
        tree,
        quad_order=q_order,
        near_field_table=table,
        kernel=LaplaceKernel(3),
        tol=1e-9,
        order=26,
        precision="fp64",
        pde_conforming=False,
    )
    density = extended.density
    u = solver.solve(np.asarray(mesh.get_q_weights()) * density, density)
    u = np.asarray(u.get(actx.queue) if hasattr(u, "get") else u)

    # 4. check: u - exact is harmonic in the body
    error = (u - exact_solution(nodes)).reshape(-1, q_order, q_order, q_order)
    corner = nodes.reshape(-1, q_order**3, 3).min(1)
    unit = (leggauss(q_order)[0] + 1) / 2
    lower = corner - extension.box_size * unit[0]

    def evaluate(x: np.ndarray) -> np.ndarray:
        """Values of the box polynomials of the error at free points."""
        centre = -1 + extension.box_size * (
            np.floor((x + 1) / extension.box_size) + 0.5
        )
        middle = lower + extension.box_size / 2
        box = np.array([np.abs(middle - c).sum(1).argmin() for c in centre])
        t = (x - lower[box]) / extension.box_size
        basis = [evaluate_lagrange_basis_1d_all(unit, t[:, a]) for a in range(3)]
        return np.einsum("in,jn,kn,nijk->n", *basis, error[box])

    sphere, weights = sphere_rule(12)
    centre, radius = np.array([0.1, 0.0, 0.0]), 0.5
    mean = weights @ evaluate(centre + radius * sphere)
    defect = abs(mean - evaluate(centre[None])[0])
    print(f"mean value defect: {defect:.3e} (largest |u|: {np.abs(u).max():.3e})")
    if not extended.ok or not defect < (1e-7 if smoke else 1e-8):
        raise RuntimeError("the potential of the extended source is not accurate")


if __name__ == "__main__":
    main()
