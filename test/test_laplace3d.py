# SPDX-License-Identifier: MIT
"""Accuracy test for the 3D Laplace kernel on a sumpy calculus patch."""


import numpy as np

from sumpy.point_calculus import CalculusPatch


dim = 3
patch_order = 3


def make_patch(center, size):
    return CalculusPatch(center=center, h=size, order=patch_order)


def test_patch_laplace():

    rep = 3
    size = 0.05

    import random

    for _ in range(rep):
        center = [random.uniform(-1, 1) for d in range(dim)]
        patch = make_patch(center, size)

        f_values = 1 / 6 * (patch.x ** 2 + patch.y ** 2 + patch.z ** 2)

        lap = patch.laplace(f_values)

        assert np.max(np.abs(lap - 1)) < 1e-4
