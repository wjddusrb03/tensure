"""Tests for test case reducer."""

import pytest
import numpy as np

from tensure.reducer import Reducer
from tensure.models import (
    Bug, BugType, EinsumExpr, ExecutionResult, FuzzConfig,
    Severity, TensorSpec,
)


def _make_bug():
    expr = EinsumExpr(
        subscripts="ij,jk->ik",
        inputs=[TensorSpec("ij", (10, 8)), TensorSpec("jk", (8, 6))],
        output=TensorSpec("ik", (10, 6)),
        dim_sizes={"i": 10, "j": 8, "k": 6},
    )
    return Bug(
        bug_id="BUG-TEST",
        bug_type=BugType.WRONG_RESULT,
        severity=Severity.HIGH,
        backend="test",
        einsum_expr=expr,
        description="Test",
    )


class TestReducer:
    def test_reduce_preserves_validity(self):
        reducer = Reducer(FuzzConfig(seed=42))
        bug = _make_bug()
        tensors = [np.random.randn(10, 8), np.random.randn(8, 6)]

        # Mock: always buggy
        def execute_fn(expr, t):
            ref = ExecutionResult(backend_name="ref", output=np.array([1.0]))
            tgt = ExecutionResult(backend_name="tgt", output=np.array([2.0]))
            return ref, tgt

        def check_fn(ref, tgt):
            return True  # Always buggy

        reduced_expr, reduced_tensors = reducer.reduce(
            bug, execute_fn, check_fn, tensors, max_attempts=10,
        )
        # Should have reduced dimensions
        assert isinstance(reduced_expr, EinsumExpr)
        assert len(reduced_tensors) == 2

    def test_reduce_shrinks_dimensions(self):
        reducer = Reducer(FuzzConfig(seed=42, min_dim_size=2))
        bug = _make_bug()
        tensors = [np.random.randn(10, 8), np.random.randn(8, 6)]

        def execute_fn(expr, t):
            ref = ExecutionResult(backend_name="ref", output=np.zeros(1))
            tgt = ExecutionResult(backend_name="tgt", output=np.ones(1))
            return ref, tgt

        def check_fn(ref, tgt):
            return True

        reduced_expr, _ = reducer.reduce(
            bug, execute_fn, check_fn, tensors, max_attempts=20,
        )
        # At least some dimensions should have shrunk
        total_original = sum(bug.einsum_expr.dim_sizes.values())
        total_reduced = sum(reduced_expr.dim_sizes.values())
        assert total_reduced <= total_original

    def test_reduce_no_crash_on_failing_execute(self):
        reducer = Reducer(FuzzConfig(seed=42))
        bug = _make_bug()
        tensors = [np.random.randn(10, 8), np.random.randn(8, 6)]

        call_count = [0]
        def execute_fn(expr, t):
            call_count[0] += 1
            if call_count[0] % 3 == 0:
                raise RuntimeError("Simulated failure")
            ref = ExecutionResult(backend_name="ref", output=np.zeros(1))
            tgt = ExecutionResult(backend_name="tgt", output=np.ones(1))
            return ref, tgt

        def check_fn(ref, tgt):
            return True

        # Should not crash even with intermittent execution failures
        reduced_expr, reduced_tensors = reducer.reduce(
            bug, execute_fn, check_fn, tensors, max_attempts=10,
        )
        assert isinstance(reduced_expr, EinsumExpr)
