"""Tests for metamorphic mutation operators."""

import random
import pytest
import numpy as np

from tensure.mutator import Mutator
from tensure.models import (
    EinsumExpr, FuzzConfig, MutationType, StorageFormat, TensorSpec,
)


def _matmul_expr():
    return EinsumExpr(
        subscripts="ij,jk->ik",
        inputs=[
            TensorSpec("ij", (3, 4), StorageFormat.DENSE, "T0"),
            TensorSpec("jk", (4, 5), StorageFormat.DENSE, "T1"),
        ],
        output=TensorSpec("ik", (3, 5)),
        dim_sizes={"i": 3, "j": 4, "k": 5},
    )


def _three_operand_expr():
    return EinsumExpr(
        subscripts="ij,jk,kl->il",
        inputs=[
            TensorSpec("ij", (3, 4), StorageFormat.DENSE, "T0"),
            TensorSpec("jk", (4, 5), StorageFormat.DENSE, "T1"),
            TensorSpec("kl", (5, 6), StorageFormat.DENSE, "T2"),
        ],
        output=TensorSpec("il", (3, 6)),
        dim_sizes={"i": 3, "j": 4, "k": 5, "l": 6},
    )


class TestOperandPermutation:
    def test_generates_permutations(self):
        mutator = Mutator(FuzzConfig(seed=42, mutations_per_expr=10))
        expr = _matmul_expr()
        mutations = mutator._operand_permutations(expr)
        assert len(mutations) >= 1
        assert all(m.mutation_type == MutationType.OPERAND_PERMUTATION for m in mutations)

    def test_permutation_changes_subscripts(self):
        mutator = Mutator(FuzzConfig(seed=42, mutations_per_expr=10))
        expr = _matmul_expr()
        mutations = mutator._operand_permutations(expr)
        # At least one should have different subscripts
        subs = {m.mutated.subscripts for m in mutations}
        assert "jk,ij->ik" in subs

    def test_three_operand_permutations(self):
        mutator = Mutator(FuzzConfig(seed=42, mutations_per_expr=20))
        expr = _three_operand_expr()
        mutations = mutator._operand_permutations(expr)
        # 3! - 1 = 5 non-identity permutations
        assert len(mutations) <= 5

    def test_permutation_preserves_dim_sizes(self):
        mutator = Mutator(FuzzConfig(seed=42))
        expr = _matmul_expr()
        mutations = mutator._operand_permutations(expr)
        for m in mutations:
            assert m.mutated.dim_sizes == expr.dim_sizes

    def test_permutation_mathematical_equivalence(self):
        """Permuted operands should give the same numpy result."""
        mutator = Mutator(FuzzConfig(seed=42, mutations_per_expr=10))
        expr = _matmul_expr()
        mutations = mutator._operand_permutations(expr)

        rng = np.random.RandomState(0)
        A = rng.randn(3, 4)
        B = rng.randn(4, 5)

        ref = np.einsum(expr.subscripts, A, B)

        for m in mutations:
            # Reorder tensors to match mutated subscripts
            tensors = [A, B]
            # Find which original tensor each mutated input corresponds to
            mut_tensors = []
            for mut_spec in m.mutated.inputs:
                for i, orig_spec in enumerate(expr.inputs):
                    if mut_spec.name == orig_spec.name:
                        mut_tensors.append(tensors[i])
                        break

            result = np.einsum(m.mutated.subscripts, *mut_tensors)
            assert np.allclose(ref, result), (
                f"Permutation {m.description} gave different result"
            )


class TestFormatMutation:
    def test_generates_format_changes(self):
        mutator = Mutator(FuzzConfig(seed=42, mutations_per_expr=10))
        expr = _matmul_expr()
        mutations = mutator._format_mutations(expr)
        assert len(mutations) >= 1
        assert all(m.mutation_type == MutationType.FORMAT_CHANGE for m in mutations)

    def test_format_changes_format(self):
        mutator = Mutator(FuzzConfig(seed=42, mutations_per_expr=10))
        expr = _matmul_expr()
        mutations = mutator._format_mutations(expr)
        for m in mutations:
            formats = [t.format for t in m.mutated.inputs]
            orig_formats = [t.format for t in expr.inputs]
            assert formats != orig_formats

    def test_preserves_subscripts(self):
        mutator = Mutator(FuzzConfig(seed=42))
        expr = _matmul_expr()
        mutations = mutator._format_mutations(expr)
        for m in mutations:
            assert m.mutated.subscripts == expr.subscripts

    def test_csr_csc_only_for_2d(self):
        """CSR/CSC should only be applied to 2D tensors."""
        mutator = Mutator(FuzzConfig(seed=42, mutations_per_expr=20))
        expr = EinsumExpr(
            subscripts="ijk,kl->ijl",
            inputs=[
                TensorSpec("ijk", (2, 3, 4), StorageFormat.DENSE, "T0"),
                TensorSpec("kl", (4, 5), StorageFormat.DENSE, "T1"),
            ],
            output=TensorSpec("ijl", (2, 3, 5)),
            dim_sizes={"i": 2, "j": 3, "k": 4, "l": 5},
        )
        mutations = mutator._format_mutations(expr)
        for m in mutations:
            for spec in m.mutated.inputs:
                if spec.rank != 2:
                    assert spec.format not in (StorageFormat.CSR, StorageFormat.CSC)


class TestMutateAll:
    def test_combined_mutations(self):
        mutator = Mutator(FuzzConfig(seed=42, mutations_per_expr=10))
        expr = _matmul_expr()
        mutations = mutator.mutate(expr)
        types = {m.mutation_type for m in mutations}
        assert MutationType.OPERAND_PERMUTATION in types
        assert MutationType.FORMAT_CHANGE in types

    def test_respects_max_mutations(self):
        mutator = Mutator(FuzzConfig(seed=42, mutations_per_expr=3))
        expr = _three_operand_expr()
        mutations = mutator.mutate(expr)
        assert len(mutations) <= 3

    def test_single_operand_no_permutation(self):
        """Single-operand expressions can't have permutations."""
        mutator = Mutator(FuzzConfig(seed=42))
        expr = EinsumExpr(
            subscripts="ij->i",
            inputs=[TensorSpec("ij", (3, 4), StorageFormat.DENSE, "T0")],
            output=TensorSpec("i", (3,)),
            dim_sizes={"i": 3, "j": 4},
        )
        perms = mutator._operand_permutations(expr)
        assert len(perms) == 0


class TestFormatGrid:
    def test_grid_exhaustive(self):
        mutator = Mutator(FuzzConfig(seed=42))
        expr = _matmul_expr()
        grid = mutator.generate_format_grid(expr)
        # 2 tensors, 4 formats each = 16 combos - 1 (original) = 15
        assert len(grid) == 15

    def test_grid_excludes_original(self):
        mutator = Mutator(FuzzConfig(seed=42))
        expr = _matmul_expr()
        grid = mutator.generate_format_grid(expr)
        orig_formats = tuple(t.format for t in expr.inputs)
        for m in grid:
            mut_formats = tuple(t.format for t in m.mutated.inputs)
            assert mut_formats != orig_formats
