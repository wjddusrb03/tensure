"""Sparse tensor data generator.

Creates random sparse and dense tensors matching einsum specifications
with controlled sparsity patterns.
"""

from __future__ import annotations

import random

import numpy as np

from tensure.models import EinsumExpr, FuzzConfig, StorageFormat, TensorSpec


class TensorDataGenerator:
    """Generates concrete tensor data for einsum expressions."""

    def __init__(self, config: FuzzConfig, rng: random.Random | None = None):
        self.config = config
        self.rng = rng or random.Random(config.seed)
        self._np_rng = np.random.RandomState(
            config.seed if config.seed is not None else None
        )

    def generate_for_expr(
        self, expr: EinsumExpr,
    ) -> list[np.ndarray]:
        """Generate concrete tensor data for all inputs in an expression.

        Returns dense numpy arrays. Backend adapters convert to sparse formats.
        """
        tensors = []
        for spec in expr.inputs:
            tensor = self._generate_tensor(spec)
            tensors.append(tensor)
        return tensors

    def _generate_tensor(self, spec: TensorSpec) -> np.ndarray:
        """Generate a single tensor with controlled sparsity."""
        shape = spec.shape

        if spec.format == StorageFormat.DENSE:
            return self._generate_dense(shape)
        else:
            density = self.rng.uniform(*self.config.sparsity_range)
            return self._generate_sparse_as_dense(shape, density)

    def _generate_dense(self, shape: tuple[int, ...]) -> np.ndarray:
        """Generate a dense tensor with random values."""
        # Use a mix of value ranges to exercise different code paths
        strategy = self.rng.choice(["normal", "uniform", "integer", "special"])

        if strategy == "normal":
            return self._np_rng.randn(*shape).astype(np.float64)
        elif strategy == "uniform":
            return self._np_rng.uniform(-10, 10, size=shape).astype(np.float64)
        elif strategy == "integer":
            return self._np_rng.randint(-5, 6, size=shape).astype(np.float64)
        else:  # special
            return self._generate_special_values(shape)

    def _generate_sparse_as_dense(
        self, shape: tuple[int, ...], density: float,
    ) -> np.ndarray:
        """Generate a sparse tensor stored as dense numpy array.

        Creates a tensor where (1-density) fraction of elements are zero.
        """
        total = int(np.prod(shape))
        nnz = max(1, int(total * density))

        data = np.zeros(shape, dtype=np.float64)
        flat = data.ravel()

        # Choose random positions for nonzero elements
        positions = self._np_rng.choice(total, size=min(nnz, total), replace=False)
        values = self._np_rng.randn(len(positions))
        flat[positions] = values

        return data

    def _generate_special_values(self, shape: tuple[int, ...]) -> np.ndarray:
        """Generate tensor with special floating-point values.

        Tests compiler handling of edge cases: zeros, very small/large values,
        negative zeros, etc.
        """
        data = self._np_rng.randn(*shape).astype(np.float64)
        flat = data.ravel()
        n = len(flat)

        # Inject some special values
        num_special = max(1, n // 5)
        positions = self._np_rng.choice(n, size=num_special, replace=False)

        special_pool = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1e-15,     # Very small
            -1e-15,
            1e10,      # Large
            -1e10,
        ]

        for pos in positions:
            flat[pos] = self.rng.choice(special_pool)

        return data

    def generate_identity_matrix(self, size: int) -> np.ndarray:
        """Generate an identity matrix (useful for metamorphic testing)."""
        return np.eye(size, dtype=np.float64)

    def generate_zero_tensor(self, shape: tuple[int, ...]) -> np.ndarray:
        """Generate an all-zero tensor."""
        return np.zeros(shape, dtype=np.float64)

    def generate_permuted_data(
        self, tensors: list[np.ndarray], perm: list[int],
    ) -> list[np.ndarray]:
        """Permute the order of tensors (for commutativity testing)."""
        return [tensors[i] for i in perm]

    def clone_with_different_seed(self) -> TensorDataGenerator:
        """Create a new generator with a different random seed."""
        new_seed = self.rng.randint(0, 2**31)
        new_config = FuzzConfig(
            **{
                k: getattr(self.config, k)
                for k in self.config.__dataclass_fields__
                if k != "seed"
            },
            seed=new_seed,
        )
        return TensorDataGenerator(new_config)
