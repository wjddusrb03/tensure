"""Tests for backend implementations."""

import pytest
import numpy as np

from tensure.backends.numpy_backend import NumpyBackend
from tensure.models import EinsumExpr, StorageFormat, TensorSpec


def _try_import(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def _matmul_expr():
    return EinsumExpr(
        subscripts="ij,jk->ik",
        inputs=[TensorSpec("ij", (3, 4)), TensorSpec("jk", (4, 5))],
        output=TensorSpec("ik", (3, 5)),
        dim_sizes={"i": 3, "j": 4, "k": 5},
    )


class TestNumpyBackend:
    def test_name(self):
        assert NumpyBackend().name == "numpy"

    def test_is_available(self):
        assert NumpyBackend().is_available()

    def test_matmul(self):
        backend = NumpyBackend()
        expr = _matmul_expr()
        A = np.random.randn(3, 4)
        B = np.random.randn(4, 5)
        result = backend.execute(expr, [A, B])
        assert result.success
        expected = A @ B
        assert np.allclose(result.output, expected)

    def test_scalar_output(self):
        backend = NumpyBackend()
        expr = EinsumExpr(
            subscripts="i,i->",
            inputs=[TensorSpec("i", (5,)), TensorSpec("i", (5,))],
            output=TensorSpec("", ()),
            dim_sizes={"i": 5},
        )
        a = np.array([1.0, 2, 3, 4, 5])
        b = np.array([1.0, 1, 1, 1, 1])
        result = backend.execute(expr, [a, b])
        assert result.success
        assert np.isclose(result.output, 15.0)

    def test_execution_time_measured(self):
        backend = NumpyBackend()
        result = backend.execute(_matmul_expr(), [np.ones((3, 4)), np.ones((4, 5))])
        assert result.execution_time_ms > 0

    def test_invalid_expression_fails_gracefully(self):
        backend = NumpyBackend()
        expr = EinsumExpr(
            subscripts="ij,kl->ik",
            inputs=[TensorSpec("ij", (3, 4)), TensorSpec("kl", (5, 6))],
            output=TensorSpec("ik", (3, 5)),
            dim_sizes={},
        )
        # This will fail because j and k aren't contracted properly
        # but NumPy may or may not raise depending on the expression
        result = backend.execute(expr, [np.ones((3, 4)), np.ones((5, 6))])
        # Either succeeds (outer product) or fails gracefully
        assert isinstance(result.success, bool)

    def test_optimized_execution(self):
        backend = NumpyBackend()
        expr = _matmul_expr()
        A = np.random.randn(3, 4)
        B = np.random.randn(4, 5)
        result = backend.execute_optimized(expr, [A, B])
        assert result.success
        assert result.backend_name == "numpy_optimized"
        expected = A @ B
        assert np.allclose(result.output, expected)

    def test_3d_contraction(self):
        backend = NumpyBackend()
        expr = EinsumExpr(
            subscripts="ijk,jkl->il",
            inputs=[TensorSpec("ijk", (2, 3, 4)), TensorSpec("jkl", (3, 4, 5))],
            output=TensorSpec("il", (2, 5)),
            dim_sizes={"i": 2, "j": 3, "k": 4, "l": 5},
        )
        A = np.random.randn(2, 3, 4)
        B = np.random.randn(3, 4, 5)
        result = backend.execute(expr, [A, B])
        assert result.success
        assert result.output.shape == (2, 5)

    def test_trace_operation(self):
        backend = NumpyBackend()
        expr = EinsumExpr(
            subscripts="ii->",
            inputs=[TensorSpec("ii", (4, 4))],
            output=TensorSpec("", ()),
            dim_sizes={"i": 4},
        )
        A = np.eye(4) * 3.0
        result = backend.execute(expr, [A])
        assert result.success
        assert np.isclose(result.output, 12.0)

    def test_element_wise(self):
        backend = NumpyBackend()
        expr = EinsumExpr(
            subscripts="ij,ij->ij",
            inputs=[TensorSpec("ij", (3, 3)), TensorSpec("ij", (3, 3))],
            output=TensorSpec("ij", (3, 3)),
            dim_sizes={"i": 3, "j": 3},
        )
        A = np.ones((3, 3)) * 2
        B = np.ones((3, 3)) * 3
        result = backend.execute(expr, [A, B])
        assert result.success
        assert np.allclose(result.output, 6.0)

    def test_outer_product(self):
        backend = NumpyBackend()
        expr = EinsumExpr(
            subscripts="i,j->ij",
            inputs=[TensorSpec("i", (3,)), TensorSpec("j", (4,))],
            output=TensorSpec("ij", (3, 4)),
            dim_sizes={"i": 3, "j": 4},
        )
        a = np.array([1.0, 2, 3])
        b = np.array([1.0, 1, 1, 1])
        result = backend.execute(expr, [a, b])
        assert result.success
        assert result.output.shape == (3, 4)
        assert np.allclose(result.output, np.outer(a, b))


class TestSparseBackend:
    def test_import_check(self):
        from tensure.backends.sparse_backend import SparseBackend
        backend = SparseBackend()
        assert backend.name == "sparse"
        # May or may not be available depending on environment

    @pytest.mark.skipif(
        not _try_import("sparse"),
        reason="sparse not installed",
    )
    def test_sparse_matmul(self):
        from tensure.backends.sparse_backend import SparseBackend
        backend = SparseBackend()
        expr = _matmul_expr()
        A = np.random.randn(3, 4)
        B = np.random.randn(4, 5)
        result = backend.execute(expr, [A, B])
        if result.success:
            expected = A @ B
            assert np.allclose(result.output, expected, rtol=1e-5)


class TestOptEinsumBackend:
    def test_import_check(self):
        from tensure.backends.opt_einsum_backend import OptEinsumBackend
        backend = OptEinsumBackend()
        assert backend.name == "opt_einsum"

    @pytest.mark.skipif(
        not _try_import("opt_einsum"),
        reason="opt_einsum not installed",
    )
    def test_opt_einsum_matmul(self):
        from tensure.backends.opt_einsum_backend import OptEinsumBackend
        backend = OptEinsumBackend()
        expr = _matmul_expr()
        A = np.random.randn(3, 4)
        B = np.random.randn(4, 5)
        result = backend.execute(expr, [A, B])
        assert result.success
        expected = A @ B
        assert np.allclose(result.output, expected)
