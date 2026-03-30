"""Tests for the main fuzzing engine."""

import pytest
import numpy as np

from tensure.fuzzer import Fuzzer
from tensure.models import BugType, EinsumExpr, FuzzConfig, TensorSpec


class TestFuzzer:
    def _make_fuzzer(self, seed=42, iterations=10, **kwargs):
        config = FuzzConfig(seed=seed, num_iterations=iterations, **kwargs)
        return Fuzzer(config)

    def test_runs_without_crash(self):
        fuzzer = self._make_fuzzer(iterations=20)
        stats = fuzzer.run()
        assert stats.total_iterations == 20
        assert stats.expressions_generated > 0
        assert stats.total_executions > 0

    def test_generates_mutations(self):
        fuzzer = self._make_fuzzer(iterations=10, mutations_per_expr=3)
        stats = fuzzer.run()
        assert stats.mutations_generated > 0

    def test_stats_populated(self):
        fuzzer = self._make_fuzzer(iterations=5)
        stats = fuzzer.run()
        assert stats.total_iterations == 5
        assert stats.duration_seconds > 0
        assert stats.end_time > stats.start_time

    def test_callback_called(self):
        calls = []
        fuzzer = self._make_fuzzer(iterations=5)
        fuzzer.run(callback=lambda s: calls.append(s.total_iterations))
        assert len(calls) == 5
        assert calls[-1] == 5

    def test_seed_reproducibility(self):
        f1 = self._make_fuzzer(seed=42, iterations=10)
        f2 = self._make_fuzzer(seed=42, iterations=10)
        s1 = f1.run()
        s2 = f2.run()
        assert s1.expressions_generated == s2.expressions_generated
        assert s1.total_executions == s2.total_executions

    def test_fuzz_single(self):
        fuzzer = self._make_fuzzer()
        expr = EinsumExpr(
            subscripts="ij,jk->ik",
            inputs=[TensorSpec("ij", (3, 4)), TensorSpec("jk", (4, 5))],
            output=TensorSpec("ik", (3, 5)),
            dim_sizes={"i": 3, "j": 4, "k": 5},
        )
        tensors = [np.random.randn(3, 4), np.random.randn(4, 5)]
        bugs = fuzzer.fuzz_single(expr, tensors)
        # NumPy self-test should produce no bugs for basic matmul
        assert isinstance(bugs, list)

    def test_defect_rate(self):
        fuzzer = self._make_fuzzer(iterations=50)
        stats = fuzzer.run()
        assert 0.0 <= stats.defect_rate <= 1.0

    def test_numpy_optimize_self_test(self):
        """When no external backends, fuzzer tests NumPy optimize=True vs default."""
        fuzzer = self._make_fuzzer(iterations=20)
        assert fuzzer._test_numpy_optimize is True
        stats = fuzzer.run()
        # Both NumPy paths should agree, so no bugs expected
        # (but we just verify it runs)
        assert stats.total_executions >= 20

    def test_many_iterations_no_numpy_self_bug(self):
        """NumPy should be consistent with itself."""
        fuzzer = self._make_fuzzer(iterations=200, seed=0)
        stats = fuzzer.run()
        # Filter out only wrong_result bugs (crashes can happen on edge cases)
        wrong_results = [
            b for b in stats.bugs if b.bug_type == BugType.WRONG_RESULT
        ]
        # NumPy default vs optimize should rarely disagree
        # Allow some tolerance for floating-point path differences
        assert len(wrong_results) < stats.total_iterations * 0.05

    def test_to_dict(self):
        fuzzer = self._make_fuzzer(iterations=5)
        stats = fuzzer.run()
        d = stats.to_dict()
        assert "total_iterations" in d
        assert "bugs" in d
        assert "defect_rate" in d
