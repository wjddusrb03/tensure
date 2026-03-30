"""Tests for constraint-based einsum generator."""

import random
import pytest
import numpy as np

from tensure.generator import EinsumGenerator, validate_einsum
from tensure.models import EinsumExpr, FuzzConfig, TensorSpec


class TestEinsumGenerator:
    def _make_gen(self, seed=42, **kwargs):
        config = FuzzConfig(seed=seed, **kwargs)
        return EinsumGenerator(config, random.Random(seed))

    def test_generates_valid_expression(self):
        gen = self._make_gen()
        expr = gen.generate()
        is_valid, error = validate_einsum(expr)
        assert is_valid, f"Invalid expression: {error} ({expr.subscripts})"

    def test_100_percent_validity(self):
        """Core TENSURE claim: 100% semantic validity."""
        gen = self._make_gen(seed=0)
        for i in range(500):
            expr = gen.generate()
            is_valid, error = validate_einsum(expr)
            assert is_valid, f"Iteration {i}: {error} ({expr.subscripts})"

    def test_subscripts_format(self):
        gen = self._make_gen()
        expr = gen.generate()
        assert "->" in expr.subscripts
        parts = expr.subscripts.split("->")
        assert len(parts) == 2

    def test_operand_count_bounds(self):
        gen = self._make_gen(max_operands=3)
        for _ in range(100):
            expr = gen.generate()
            assert 2 <= expr.num_operands <= 3

    def test_rank_bounds(self):
        gen = self._make_gen(max_rank=2)
        for _ in range(100):
            expr = gen.generate()
            for t in expr.inputs:
                assert 1 <= t.rank <= 2

    def test_dim_size_bounds(self):
        gen = self._make_gen(min_dim_size=2, max_dim_size=5)
        for _ in range(100):
            expr = gen.generate()
            for size in expr.dim_sizes.values():
                assert 2 <= size <= 5

    def test_shapes_match_dim_sizes(self):
        gen = self._make_gen()
        for _ in range(100):
            expr = gen.generate()
            for spec in expr.inputs:
                for char, size in zip(spec.indices, spec.shape):
                    assert expr.dim_sizes[char] == size

    def test_contraction_indices_in_multiple_inputs(self):
        """Every contraction index must appear in >= 2 input tensors."""
        gen = self._make_gen()
        for _ in range(200):
            expr = gen.generate()
            for cidx in expr.contraction_indices:
                count = sum(1 for t in expr.inputs if cidx in t.indices)
                assert count >= 2, (
                    f"Contraction index '{cidx}' in only {count} input(s) "
                    f"for {expr.subscripts}"
                )

    def test_output_subset_of_inputs(self):
        gen = self._make_gen()
        for _ in range(200):
            expr = gen.generate()
            all_input_indices = set()
            for t in expr.inputs:
                all_input_indices.update(t.indices)
            for c in expr.output.indices:
                assert c in all_input_indices

    def test_numpy_execution(self):
        """Generated expressions must execute successfully with numpy."""
        gen = self._make_gen()
        rng = np.random.RandomState(42)
        for _ in range(100):
            expr = gen.generate()
            tensors = [rng.randn(*t.shape) for t in expr.inputs]
            result = np.einsum(expr.subscripts, *tensors)
            assert result.shape == expr.output.shape

    def test_batch_generation(self):
        gen = self._make_gen()
        batch = gen.generate_batch(50)
        assert len(batch) == 50
        for expr in batch:
            is_valid, _ = validate_einsum(expr)
            assert is_valid

    def test_stats_tracking(self):
        gen = self._make_gen()
        gen.generate_batch(10)
        assert gen.stats.total_generated == 10
        assert gen.stats.total_invalid == 0

    def test_reproducibility(self):
        g1 = self._make_gen(seed=123)
        g2 = self._make_gen(seed=123)
        for _ in range(20):
            e1 = g1.generate()
            e2 = g2.generate()
            assert e1.subscripts == e2.subscripts
            assert e1.dim_sizes == e2.dim_sizes

    def test_different_seeds_different_results(self):
        g1 = self._make_gen(seed=1)
        g2 = self._make_gen(seed=999)
        e1 = g1.generate()
        e2 = g2.generate()
        # Very unlikely to be identical with different seeds
        assert e1.subscripts != e2.subscripts or e1.dim_sizes != e2.dim_sizes


class TestGenerateTargeted:
    def _make_gen(self, seed=42):
        return EinsumGenerator(FuzzConfig(seed=seed), random.Random(seed))

    def test_require_contraction(self):
        gen = self._make_gen()
        for _ in range(50):
            expr = gen.generate_targeted(require_contraction=True)
            assert len(expr.contraction_indices) > 0

    def test_require_scalar_output(self):
        gen = self._make_gen()
        for _ in range(50):
            expr = gen.generate_targeted(require_scalar_output=True)
            assert expr.output.rank == 0

    def test_min_operands(self):
        gen = self._make_gen()
        for _ in range(50):
            expr = gen.generate_targeted(min_operands=3)
            assert expr.num_operands >= 3


class TestValidateEinsum:
    def test_valid_matmul(self):
        expr = EinsumExpr(
            subscripts="ij,jk->ik",
            inputs=[TensorSpec("ij", (3, 4)), TensorSpec("jk", (4, 5))],
            output=TensorSpec("ik", (3, 5)),
            dim_sizes={"i": 3, "j": 4, "k": 5},
        )
        is_valid, error = validate_einsum(expr)
        assert is_valid, error

    def test_missing_arrow(self):
        expr = EinsumExpr(
            subscripts="ij,jk",
            inputs=[TensorSpec("ij", (3, 4)), TensorSpec("jk", (4, 5))],
            output=TensorSpec("ik", (3, 5)),
            dim_sizes={},
        )
        is_valid, _ = validate_einsum(expr)
        assert not is_valid

    def test_operand_count_mismatch(self):
        expr = EinsumExpr(
            subscripts="ij,jk,kl->il",
            inputs=[TensorSpec("ij", (3, 4)), TensorSpec("jk", (4, 5))],
            output=TensorSpec("il", (3, 6)),
            dim_sizes={},
        )
        is_valid, _ = validate_einsum(expr)
        assert not is_valid

    def test_rank_mismatch(self):
        expr = EinsumExpr(
            subscripts="ijk,jk->ik",
            inputs=[TensorSpec("ij", (3, 4)), TensorSpec("jk", (4, 5))],
            output=TensorSpec("ik", (3, 5)),
            dim_sizes={},
        )
        is_valid, _ = validate_einsum(expr)
        assert not is_valid

    def test_output_index_not_in_inputs(self):
        expr = EinsumExpr(
            subscripts="ij,jk->il",
            inputs=[TensorSpec("ij", (3, 4)), TensorSpec("jk", (4, 5))],
            output=TensorSpec("il", (3, 6)),
            dim_sizes={"i": 3, "j": 4, "k": 5, "l": 6},
        )
        is_valid, error = validate_einsum(expr)
        assert not is_valid
        assert "'l'" in error

    def test_contraction_index_in_only_one_input(self):
        expr = EinsumExpr(
            subscripts="ij,kl->il",
            inputs=[TensorSpec("ij", (3, 4)), TensorSpec("kl", (5, 6))],
            output=TensorSpec("il", (3, 6)),
            dim_sizes={"i": 3, "j": 4, "k": 5, "l": 6},
        )
        is_valid, error = validate_einsum(expr)
        assert not is_valid
        assert "Contraction index" in error
