"""Translation-resolved transforms for complete, commensurate q grids."""

import numpy as np
from scipy import fft

from cellconstructor.Units import BOHR_TO_ANGSTROM


class SupercellFourier:
    """Unitary transforms in the supplied real-space atom and q-point order.

    The atom map is zero-based. An integer supercell matrix may include shear.
    Diagonal grids use FFTs, while other lattices use bounded direct transforms.
    """

    def __init__(self, primitive, supercell, q_points, atom_map):
        cell = np.asarray(primitive.unit_cell)
        matrix = supercell.unit_cell @ np.linalg.inv(cell)
        lattice = np.rint(matrix).astype(int)
        if not np.allclose(matrix, lattice, atol=1e-7, rtol=0):
            raise ValueError("Supercell must be an integer multiple of the input cell")
        self.nq = abs(round(np.linalg.det(lattice)))
        self.nat = primitive.N_atoms
        self.ndof = 3 * self.nat
        q_fractional = np.asarray(q_points) @ cell.T
        atom_map = np.asarray(atom_map)
        if (
            self.nq == 0
            or q_fractional.shape != (self.nq, 3)
            or atom_map.shape != (self.nq * self.nat,)
            or not np.issubdtype(atom_map.dtype, np.integer)
            or np.any((atom_map < 0) | (atom_map >= self.nat))
        ):
            raise ValueError("Expected a complete q grid and a matching atom map")

        shifts = (supercell.coords - primitive.coords[atom_map]) @ np.linalg.inv(cell)
        if not np.allclose(
            shifts, np.rint(shifts), atol=1e-8, rtol=0
        ) or not np.array_equal(np.asarray(primitive.atoms)[atom_map], supercell.atoms):
            raise ValueError(
                "Supercell atoms must be ordered copies of the input basis"
            )
        shifts = np.rint(shifts).astype(int)
        delta = q_fractional @ lattice.T
        if not np.allclose(delta, np.rint(delta), atol=1e-8, rtol=0):
            raise ValueError("q points are not commensurate with the supercell")
        self.q_keys = self._keys(q_fractional)
        self._q_lookup = {tuple(key): i for i, key in enumerate(self.q_keys)}
        if len(self._q_lookup) != self.nq:
            raise ValueError("Duplicate q points modulo reciprocal lattice vectors")
        self.minus_q = self.q_indices(-self.q_keys)
        self.gamma = self._q_lookup[(0, 0, 0)]

        diagonal = lattice.diagonal()
        if np.all(diagonal > 0) and np.array_equal(lattice, np.diag(diagonal)):
            self._shape = tuple(diagonal)
            real_index = np.ravel_multi_index((shifts % diagonal).T, self._shape)
            q_index = np.rint(q_fractional * diagonal).astype(int) % diagonal
            self._q_order = np.ravel_multi_index(q_index.T, self._shape)
        else:
            self._shape = None
            keys = self._keys(shifts @ np.linalg.inv(lattice))
            _, real_index = np.unique(keys, axis=0, return_inverse=True)
        if np.unique(real_index * self.nat + atom_map).size != self.nq * self.nat:
            raise ValueError(
                "The atom map does not cover every basis site in every cell"
            )
        order = np.argsort(real_index * self.nat + atom_map)
        self._shifts = shifts[order[:: self.nat]]
        self._fractional_q = self.q_keys / self.nq
        self.atom_order = order.reshape(self.nq, self.nat)
        self._inverse_order = np.argsort(order)

    @classmethod
    def from_phonons(cls, dyn):
        supercell, atom_map = dyn.structure.generate_supercell(
            dyn.GetSupercell(), get_itau=True
        )
        return cls(dyn.structure, supercell, dyn.q_tot, atom_map)

    def _keys(self, fractional):
        return np.rint(fractional * self.nq).astype(int) % self.nq

    def q_indices(self, keys):
        return np.fromiter(
            (self._q_lookup[tuple(key)] for key in np.asarray(keys) % self.nq),
            dtype=np.intp,
            count=len(keys),
        )

    def _phase(self, start, stop):
        return np.exp(
            -2j * np.pi * (self._fractional_q[start:stop] @ self._shifts.T)
        ) / np.sqrt(self.nq)

    def forward(self, vectors):
        """Map (..., 3*N_supercell) vectors to (..., nq, 3*N_primitive)."""
        vectors = np.asarray(vectors)
        if vectors.shape[-1] != self.nq * self.ndof:
            raise ValueError("Unexpected supercell vector dimensions")
        if vectors.ndim == 2 and len(vectors) > 128:
            result = np.empty(
                (len(vectors), self.nq, self.ndof), dtype=np.result_type(vectors, 1j)
            )
            for start in range(0, len(vectors), 128):
                sl = slice(start, start + 128)
                result[sl] = self.forward(vectors[sl])
            return result
        ordered = vectors.reshape(*vectors.shape[:-1], self.nq * self.nat, 3)[
            ..., self.atom_order, :
        ]
        ordered = ordered.reshape(*vectors.shape[:-1], self.nq, self.ndof)
        if self._shape is not None:
            grid = ordered.reshape(*vectors.shape[:-1], *self._shape, self.ndof)
            transformed = fft.fftn(grid, axes=(-4, -3, -2), norm="ortho")
            return transformed.reshape(ordered.shape)[..., self._q_order, :]
        result = np.empty(ordered.shape, dtype=np.result_type(vectors, 1j))
        for start in range(0, self.nq, 64):
            stop = min(start + 64, self.nq)
            result[..., start:stop, :] = self._phase(start, stop) @ ordered
        return result

    def inverse(self, vectors, *, real=False):
        """Map q vectors to the supercell atom order, optionally returning the real part."""
        vectors = np.asarray(vectors)
        if vectors.shape[-2:] != (self.nq, self.ndof):
            raise ValueError("Unexpected q-space vector dimensions")
        if vectors.ndim == 3 and len(vectors) > 128:
            dtype = (
                np.result_type(vectors.real, 1.0)
                if real
                else np.result_type(vectors, 1j)
            )
            result = np.empty((len(vectors), self.nq * self.ndof), dtype=dtype)
            for start in range(0, len(vectors), 128):
                sl = slice(start, start + 128)
                result[sl] = self.inverse(vectors[sl], real=real)
            return result
        if self._shape is not None:
            ordered = np.empty_like(vectors)
            ordered[..., self._q_order, :] = vectors
            grid = ordered.reshape(*vectors.shape[:-2], *self._shape, self.ndof)
            ordered = fft.ifftn(grid, axes=(-4, -3, -2), norm="ortho")
        else:
            ordered = np.zeros_like(vectors, dtype=np.result_type(vectors, 1j))
            for start in range(0, self.nq, 64):
                stop = min(start + 64, self.nq)
                ordered += (
                    self._phase(start, stop).conj().T @ vectors[..., start:stop, :]
                )
        if real:
            ordered = ordered.real
        ordered = ordered.reshape(*vectors.shape[:-2], self.nq * self.nat, 3)
        return ordered[..., self._inverse_order, :].reshape(
            *vectors.shape[:-2], self.nq * self.ndof
        )

    def force_constant_blocks(self, force_constants):
        """Project a dense matrix onto its translation-invariant q blocks."""
        if self._shape is None:
            raise ValueError(
                "Dense force-constant projection requires a diagonal supercell"
            )
        coords = np.indices(self._shape).reshape(3, -1).T
        dofs = (3 * self.atom_order[..., None] + np.arange(3)).reshape(
            self.nq, self.ndof
        )
        averaged = np.zeros(
            (self.nq, self.ndof, self.ndof), dtype=force_constants.dtype
        )
        # Accumulate the matrix at fixed R_i - R_j. Each iteration holds only
        # one block row, even when the input matrix is not symmetric.
        for i, cell in enumerate(coords):
            target = np.ravel_multi_index(
                ((cell - coords) % self._shape).T, self._shape
            )
            block_row = force_constants[dofs[i, :, None], dofs.ravel()].reshape(
                self.ndof, self.nq, self.ndof
            )
            averaged[target] += block_row.transpose(1, 0, 2)
        return (
            fft.fftn(
                averaged.reshape(*self._shape, self.ndof, self.ndof), axes=(0, 1, 2)
            ).reshape(averaged.shape)[self._q_order]
            / self.nq
        )


class FourierModes:
    """Mass-normalized auxiliary eigenmodes with conjugate bases at q and -q."""

    def __init__(self, dyn, transform=None):
        if transform is None:
            transform = SupercellFourier.from_phonons(dyn)
        self.transform = transform
        self.sqrt_mass = np.repeat(np.sqrt(dyn.structure.get_masses_array()), 3)
        matrices = np.asarray(dyn.dynmats) / self.sqrt_mass[:, None] / self.sqrt_mass
        if not np.allclose(
            matrices, matrices.conj().swapaxes(1, 2), atol=1e-10, rtol=1e-7
        ):
            raise ValueError("Non-Hermitian dynamical matrices")
        if not np.allclose(
            matrices, matrices[transform.minus_q].conj(), atol=1e-10, rtol=1e-7
        ):
            raise ValueError("Dynamical matrices must obey D(-q) = D(q)*")
        self.eigenvectors = np.empty(matrices.shape, dtype=complex)
        eigenvalues = np.empty(matrices.shape[:2])
        for iq, minus in enumerate(transform.minus_q):
            if iq > minus:
                continue
            values, vectors = np.linalg.eigh(
                matrices[iq].real if iq == minus else matrices[iq]
            )
            eigenvalues[iq] = eigenvalues[minus] = values
            self.eigenvectors[iq] = vectors
            self.eigenvectors[minus] = vectors.conj()
        self.frequencies = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues))
        self.translations = np.zeros_like(eigenvalues, dtype=bool)
        gamma = transform.gamma
        eigenvectors = self.eigenvectors[gamma] / self.sqrt_mass[:, None]
        # Match the supercell translation test, including its normalization.
        residual = np.abs(eigenvectors - np.tile(eigenvectors[:3], (transform.nat, 1)))
        self.translations[gamma] = np.sqrt(transform.nq) * residual.sum(axis=0) < 1e-6

    def widths(self, temperature, lock_low_w=False):
        """Return oscillator widths in bohr times sqrt(mass in Ry units)."""
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative")
        excluded = self.translations
        if lock_low_w:
            locked = np.abs(self.frequencies) < 3e-9
            if locked.sum() > excluded.sum():
                excluded = locked
        frequencies = self.frequencies[~excluded]
        if np.any(frequencies <= 0):
            raise ValueError(
                "Nonpositive auxiliary frequencies outside the excluded modes"
            )
        factor = 2 * frequencies
        if temperature:
            factor *= np.tanh(frequencies / (2 * 6.336857346553283e-6 * temperature))
        widths = np.zeros_like(self.frequencies)
        widths[~excluded] = 1 / np.sqrt(factor)
        return widths

    def sample_displacements(self, white_noise, temperature, lock_low_w=False):
        """Apply the covariance square root to real, unit normal input."""
        xq = self.transform.forward(white_noise)
        mode_noise = np.einsum("qij,...qi->...qj", self.eigenvectors.conj(), xq)
        weighted = mode_noise * self.widths(temperature, lock_low_w)
        displacements = np.einsum("qij,...qj->...qi", self.eigenvectors, weighted)
        displacements *= BOHR_TO_ANGSTROM / self.sqrt_mass
        return self.transform.inverse(displacements, real=True)
