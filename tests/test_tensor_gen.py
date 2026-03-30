"""Tests for tensor data generator."""

import pytest
import numpy as np

from tensure.tensor_gen import TensorDataGenerator
from tensure.models import FuzzConfig, StorageFormat, TensorSpec, EinsumExpr


class TestTensorDataGenerator:
    def _make_gen(self, seed=42, **kwargs):
        config = FuzzConfig(seed=seed, **kwargs)
        return TensorDataGenerator(config)

    def test_shapes_match_spec(self):
        gen = self._make_gen()
        expr = EinsumExpr(
            subscripts="ij,jk->ik",
            inputs=[
                TensorSpec("ij", (3, 4), StorageFormat.DENSE),
                TensorSpec("jk", (4, 5), StorageFormat.COO),
            ],
            output=TensorSpec("ik", (3, 5)),
            dim_sizes={"i": 3, "j": 4, "k": 5},
        )
        tensors = gen.generate_for_expr(expr)
        assert len(tensors) == 2
        assert tensors[0].shape == (3, 4)
        assert tensors[1].shape == (4, 5)

    def test_dtype_float64(self):
        gen = self._make_gen()
        expr = EinsumExpr(
            subscripts="ij->i",
            inputs=[TensorSpec("ij", (3, 4))],
            output=TensorSpec("i", (3,)),
            dim_sizes={"i": 3, "j": 4},
        )
        tensors = gen.generate_for_expr(expr)
        assert tensors[0].dtype == np.float64

    def test_sparse_has_zeros(self):
        gen = self._make_gen(sparsity_range=(0.01, 0.1))
        spec = TensorSpec("ij", (20, 20), format=StorageFormat.COO)
        expr = EinsumExpr(
            subscripts="ij->i",
            inputs=[spec],
            output=TensorSpec("i", (20,)),
            dim_sizes={"i": 20, "j": 20},
        )
        tensors = gen.generate_for_expr(expr)
        zero_fraction = np.mean(tensors[0] == 0)
        assert zero_fraction > 0.5  # Most elements should be zero

    def test_dense_nonzero(self):
        gen = self._make_gen()
        spec = TensorSpec("ij", (10, 10), format=StorageFormat.DENSE)
        expr = EinsumExpr(
            subscripts="ij->i",
            inputs=[spec],
            output=TensorSpec("i", (10,)),
            dim_sizes={"i": 10, "j": 10},
        )
        tensors = gen.generate_for_expr(expr)
        # Dense tensor should have mostly nonzero values
        assert np.count_nonzero(tensors[0]) > 50

    def test_identity_matrix(self):
        gen = self._make_gen()
        eye = gen.generate_identity_matrix(5)
        assert eye.shape == (5, 5)
        assert np.allclose(eye, np.eye(5))

    def test_zero_tensor(self):
        gen = self._make_gen()
        z = gen.generate_zero_tensor((3, 4))
        assert z.shape == (3, 4)
        assert np.all(z == 0)

    def test_permuted_data(self):
        gen = self._make_gen()
        tensors = [np.array([1]), np.array([2]), np.array([3])]
        perm = gen.generate_permuted_data(tensors, [2, 0, 1])
        assert np.array_equal(perm[0], np.array([3]))
        assert np.array_equal(perm[1], np.array([1]))
        assert np.array_equal(perm[2], np.array([2]))

    def test_reproducibility(self):
        g1 = self._make_gen(seed=42)
        g2 = self._make_gen(seed=42)
        spec = TensorSpec("ij", (5, 5))
        expr = EinsumExpr(
            subscripts="ij->i",
            inputs=[spec],
            output=TensorSpec("i", (5,)),
            dim_sizes={"i": 5, "j": 5},
        )
        t1 = g1.generate_for_expr(expr)
        t2 = g2.generate_for_expr(expr)
        assert np.allclose(t1[0], t2[0])

    def test_1d_tensor(self):
        gen = self._make_gen()
        expr = EinsumExpr(
            subscripts="i,i->",
            inputs=[TensorSpec("i", (5,)), TensorSpec("i", (5,))],
            output=TensorSpec("", ()),
            dim_sizes={"i": 5},
        )
        tensors = gen.generate_for_expr(expr)
        assert tensors[0].shape == (5,)
        assert tensors[1].shape == (5,)

    def test_3d_tensor(self):
        gen = self._make_gen()
        expr = EinsumExpr(
            subscripts="ijk->i",
            inputs=[TensorSpec("ijk", (2, 3, 4))],
            output=TensorSpec("i", (2,)),
            dim_sizes={"i": 2, "j": 3, "k": 4},
        )
        tensors = gen.generate_for_expr(expr)
        assert tensors[0].shape == (2, 3, 4)
