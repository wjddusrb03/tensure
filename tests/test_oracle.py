"""Tests for the metamorphic oracle."""

import pytest
import numpy as np

from tensure.oracle import Oracle
from tensure.models import (
    BugType, EinsumExpr, ExecutionResult, FuzzConfig, Mutation,
    MutationType, Severity, TensorSpec,
)


def _dummy_expr():
    return EinsumExpr(
        subscripts="ij,jk->ik",
        inputs=[TensorSpec("ij", (3, 4)), TensorSpec("jk", (4, 5))],
        output=TensorSpec("ik", (3, 5)),
        dim_sizes={"i": 3, "j": 4, "k": 5},
    )


class TestOracleCompare:
    def _oracle(self):
        return Oracle(FuzzConfig(rtol=1e-5, atol=1e-8))

    def test_identical_results_no_bug(self):
        oracle = self._oracle()
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        ref = ExecutionResult(backend_name="numpy", output=arr)
        tgt = ExecutionResult(backend_name="test", output=arr.copy())
        assert oracle.compare(ref, tgt, _dummy_expr()) is None

    def test_within_tolerance_no_bug(self):
        oracle = self._oracle()
        arr = np.array([1.0, 2.0, 3.0])
        ref = ExecutionResult(backend_name="numpy", output=arr)
        tgt = ExecutionResult(backend_name="test", output=arr + 1e-10)
        assert oracle.compare(ref, tgt, _dummy_expr()) is None

    def test_beyond_tolerance_is_bug(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0]))
        tgt = ExecutionResult(backend_name="test", output=np.array([2.0]))
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug is not None
        assert bug.bug_type == BugType.WRONG_RESULT
        assert bug.max_diff == pytest.approx(1.0)

    def test_crash_detection(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0]))
        tgt = ExecutionResult(
            backend_name="test", success=False,
            error_message="Segfault", error_type="SegmentationFault",
        )
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug is not None
        assert bug.bug_type == BugType.CRASH
        assert bug.severity == Severity.CRITICAL

    def test_timeout_detection(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0]))
        tgt = ExecutionResult(
            backend_name="test", success=False,
            error_message="Execution timeout exceeded",
        )
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug is not None
        assert bug.bug_type == BugType.TIMEOUT
        assert bug.severity == Severity.MEDIUM

    def test_rejection_detection(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0]))
        tgt = ExecutionResult(
            backend_name="test", success=False,
            error_message="Unsupported format",
        )
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug is not None
        assert bug.bug_type == BugType.REJECTION

    def test_reference_failure_no_bug(self):
        oracle = self._oracle()
        ref = ExecutionResult(
            backend_name="numpy", success=False,
            error_message="Invalid expression",
        )
        tgt = ExecutionResult(backend_name="test", output=np.array([1.0]))
        assert oracle.compare(ref, tgt, _dummy_expr()) is None

    def test_shape_mismatch(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0, 2.0]))
        tgt = ExecutionResult(backend_name="test", output=np.array([1.0]))
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug is not None
        assert bug.bug_type == BugType.WRONG_RESULT
        assert "Shape mismatch" in bug.description

    def test_nan_in_target_only(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0, 2.0]))
        tgt = ExecutionResult(backend_name="test", output=np.array([1.0, np.nan]))
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug is not None
        assert "NaN" in bug.description

    def test_inf_in_target_only(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0]))
        tgt = ExecutionResult(backend_name="test", output=np.array([np.inf]))
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug is not None
        assert "Inf" in bug.description

    def test_severity_critical_large_diff(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([0.0]))
        tgt = ExecutionResult(backend_name="test", output=np.array([100.0]))
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug.severity == Severity.CRITICAL

    def test_severity_high_medium_diff(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0]))
        tgt = ExecutionResult(backend_name="test", output=np.array([1.01]))
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug.severity == Severity.HIGH

    def test_severity_medium_small_diff(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0]))
        tgt = ExecutionResult(backend_name="test", output=np.array([1.0001]))
        bug = oracle.compare(ref, tgt, _dummy_expr())
        assert bug.severity == Severity.MEDIUM

    def test_bug_id_unique(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0]))
        tgt1 = ExecutionResult(backend_name="test", output=np.array([2.0]))
        tgt2 = ExecutionResult(backend_name="test", output=np.array([3.0]))
        bug1 = oracle.compare(ref, tgt1, _dummy_expr())
        bug2 = oracle.compare(ref, tgt2, _dummy_expr())
        assert bug1.bug_id != bug2.bug_id

    def test_both_nan_no_bug(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.array([np.nan]))
        tgt = ExecutionResult(backend_name="test", output=np.array([np.nan]))
        assert oracle.compare(ref, tgt, _dummy_expr()) is None

    def test_scalar_comparison(self):
        oracle = self._oracle()
        ref = ExecutionResult(backend_name="numpy", output=np.float64(42.0))
        tgt = ExecutionResult(backend_name="test", output=np.float64(42.0))
        assert oracle.compare(ref, tgt, _dummy_expr()) is None

    def test_mutation_recorded(self):
        oracle = self._oracle()
        expr = _dummy_expr()
        mutation = Mutation(
            original=expr, mutated=expr,
            mutation_type=MutationType.FORMAT_CHANGE,
            description="test",
        )
        ref = ExecutionResult(backend_name="numpy", output=np.array([1.0]))
        tgt = ExecutionResult(backend_name="test", output=np.array([9.0]))
        bug = oracle.compare(ref, tgt, expr, mutation=mutation)
        assert bug.mutation is not None
        assert bug.mutation.mutation_type == MutationType.FORMAT_CHANGE
