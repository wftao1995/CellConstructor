"""Measure the dense eigensystem only. Run with one BLAS thread."""

import sys
import resource
import time
import numpy as np
import cellconstructor as cc
from cellconstructor import Phonons, symmetries

s = cc.Structure.Structure(2)
s.unit_cell = np.array([[4.0, 0.0, 0.0], [0.3, 4.0, 0.0], [0.1, -0.4, 4.0]])
s.atoms[:] = ["Au", "Ag"]
s.coords[1] = [2.2, 2.1, 1.8]
s.build_masses()
grid = symmetries.GetQGrid(s.unit_cell, (8, 8, 8))
dyn = Phonons.Phonons(s, len(grid))
dyn.q_tot = list(grid)
rng = np.random.default_rng(177)
a = rng.normal(size=(6, 6))
for i, q in enumerate(grid):
    dyn.dynmats[i] = a.T @ a + np.eye(6) * (
        1 + np.cos(2 * np.pi * (s.unit_cell @ q)).sum() ** 2
    )
for i in range(4):
    dyn.dynmats[0] *= 1.001
    start = time.perf_counter()
    w, pols = dyn.DiagonalizeSupercell()
    print(
        i,
        time.perf_counter() - start,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        flush=True,
    )
    if i == 3:
        np.savez(sys.argv[1], w=w, pols=pols)
    del w, pols
