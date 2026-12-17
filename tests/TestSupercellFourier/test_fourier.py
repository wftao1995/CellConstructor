import numpy as np
import pytest

from cellconstructor import Phonons, Structure
from cellconstructor.Fourier import SupercellFourier


@pytest.mark.parametrize("sheared", [False, True])
def test_supercell_transforms(sheared):
    s = Structure.Structure(2)
    s.unit_cell = np.array([[3.0, 0.0, 0.0], [-0.2, 3.4, 0.0], [0.4, 0.3, 5.0]])
    s.coords[1] = np.array([0.3, 0.2, 0.4]) @ s.unit_cell
    s.atoms = ["Na", "Cl"]
    s.build_masses()
    lattice = np.diag([2, 3, 1])
    if sheared:
        lattice[0, 1] = 1
    inv = np.linalg.inv(lattice)
    cells = np.indices((2, 3, 1)).reshape(3, -1).T
    sc = Structure.Structure(12)
    sc.unit_cell = lattice @ s.unit_cell
    labels = np.tile([0, 1], len(cells))
    shifts = np.repeat(cells, 2, axis=0)
    rng = np.random.default_rng(33)
    shuffle = rng.permutation(len(labels))
    labels, shifts = labels[shuffle], shifts[shuffle]
    sc.atoms = list(np.asarray(s.atoms)[labels])
    sc.coords = s.coords[labels] + shifts @ s.unit_cell
    grid = np.indices((2, 3, 1)).reshape(3, -1).T
    q = grid @ inv.T @ np.linalg.inv(s.unit_cell).T
    q = q[rng.permutation(len(q))]
    transform = SupercellFourier(s, sc, q, labels)

    x = rng.normal(size=(131, 36))
    phase = np.exp(-2j * np.pi * (q @ (shifts @ s.unit_cell).T)) / np.sqrt(6)
    action = (phase[:, :, None] * np.eye(2)[labels]).transpose(0, 2, 1)
    reference = np.einsum("qai,sik->sqak", action, x.reshape(len(x), 12, 3))
    np.testing.assert_allclose(
        transform.forward(x), reference.reshape(len(x), 6, 6), atol=2e-14
    )
    np.testing.assert_allclose(transform.inverse(transform.forward(x)), x, atol=2e-14)
    real = transform.inverse(transform.forward(x), real=True)
    assert np.isrealobj(real)
    np.testing.assert_allclose(real, x, atol=2e-14)
    assert transform.forward(x[:0]).shape == (0, 6, 6)
    assert transform.inverse(transform.forward(x[:0])).shape == (0, 36)

    matrix = rng.normal(size=(36, 36))
    matrix2 = rng.normal(size=(36, 36))
    reference = np.kron(action, np.eye(3))
    np.testing.assert_allclose(
        Phonons.GetDynQFromFCSupercell(matrix, q, s, sc, itau=labels),
        reference @ matrix @ reference.conj().transpose(0, 2, 1),
        atol=2e-14,
    )
    if not sheared:
        pair = Phonons.GetDynQFromFCSupercell_parallel(
            matrix, q, s, sc, itau=labels, fc2=matrix2
        )
        np.testing.assert_allclose(
            pair[1],
            reference @ matrix2 @ reference.conj().transpose(0, 2, 1),
            atol=2e-14,
        )


def test_fft_rejects_incomplete_mesh():
    s = Structure.Structure(1)
    s.unit_cell = np.eye(3) * 4
    sc, labels = s.generate_supercell((2, 1, 1), get_itau=True)
    with pytest.raises(ValueError, match="Duplicate"):
        SupercellFourier(s, sc, np.zeros((2, 3)), labels)
