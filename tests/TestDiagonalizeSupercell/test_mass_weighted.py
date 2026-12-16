import numpy as np
import pytest
from cellconstructor import Methods, Phonons, Structure


def test_translation_threshold():
    masses = np.array([1.0, 4.0, 9.0])
    pols = np.zeros((9, 4), order="F")
    pols[::3, 0] = np.sqrt(masses)
    pols[3, 1:] = [1.0e-6, 2.0e-6, 1.2e-6]
    pols[6, -1] = 1.5e-6
    np.testing.assert_array_equal(
        Methods.get_translations(pols, masses), [True, True, False, False]
    )


@pytest.mark.parametrize("shape", [(6,), (1, 6), (11, 6)])
def test_real_space_forces_without_mass_weighted_basis(shape):
    s = Structure.Structure(2)
    s.unit_cell = np.eye(3) * 4
    s.coords[1] = 2.0
    s.atoms[:] = ["Au", "Ag"]
    s.build_masses()
    dyn = Phonons.Phonons(s)
    rng = np.random.default_rng(42)
    pols, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    w = np.array([-0.01, 0.0, 0.0, 0.01, 0.015, 0.02])
    w.flags.writeable = pols.flags.writeable = False
    u = rng.normal(size=shape) * 0.01
    ep = pols * np.repeat(np.sqrt(s.get_masses_array()), 3)[:, None]
    x = (u * Phonons.A_TO_BOHR) @ ep
    w2 = w**2 * np.sign(w)
    energy, forces = dyn.get_energy_forces(
        None, displacement=u, vector1d=True, w_pols=(w, pols)
    )
    np.testing.assert_allclose(energy, 0.5 * np.sum(x**2 * w2, axis=-1), atol=1e-12)
    np.testing.assert_allclose(forces, -(x * w2) @ ep.T * Phonons.A_TO_BOHR, atol=1e-12)
    dyn.GetHarmonicFreeEnergy(300, allow_imaginary_freq=True, w_pols=(w, pols))
    assert w[0] == -0.01
