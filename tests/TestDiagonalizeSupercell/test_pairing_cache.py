import numpy as np

from cellconstructor.Phonons import _permute_columns_inplace, _q_pair_masks


def test_pairing_depends_on_grid_order_and_cell():
    bg = np.eye(3)
    grid = np.zeros((4, 3))
    grid[:, 0] = [0, .25, .5, .75]

    def masks():
        return _q_pair_masks(bg.tobytes(), grid.tobytes(), 1e-5)

    skip, single = masks()
    np.testing.assert_array_equal(skip, [False, False, False, True])
    np.testing.assert_array_equal(single, [True, False, True, False])
    assert not skip.flags.writeable and not single.flags.writeable
    assert masks()[0] is skip
    grid[[2, 3]] = grid[[3, 2]]
    np.testing.assert_array_equal(masks()[0], [False, False, True, False])
    bg[0, 0] = 2.
    np.testing.assert_array_equal(masks()[0], np.zeros(4, dtype=bool))
    np.testing.assert_array_equal(masks()[1], [True, False, False, False])


def test_eigenvector_permutation():
    rng = np.random.default_rng(71)
    for size in (1, 2, 9, 101):
        matrix = np.asfortranarray(rng.normal(size=(size, size)))
        order = rng.permutation(size)
        expected = matrix[:, order]
        _permute_columns_inplace(matrix, order)
        np.testing.assert_array_equal(matrix, expected)
        assert matrix.flags.f_contiguous
