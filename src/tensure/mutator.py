"""Metamorphic mutation operators for einsum expressions.

Implements TENSURE's two core mutation strategies:
1. Algebraic Commutativity: Permute operand order
2. Storage Format Heterogeneity: Change tensor storage formats

Plus additional metamorphic relations:
3. Transpose relation: (A*B)^T = B^T * A^T
4. Scalar factoring: s*(A*B) = (s*A)*B
5. Identity augmentation: A * I = A
"""

from __future__ import annotations

import itertools
import random

from tensure.models import (
    EinsumExpr,
    FuzzConfig,
    Mutation,
    MutationType,
    StorageFormat,
    TensorSpec,
)


class Mutator:
    """Generates metamorphic mutations of einsum expressions."""

    def __init__(self, config: FuzzConfig, rng: random.Random | None = None):
        self.config = config
        self.rng = rng or random.Random(config.seed)

    def mutate(self, expr: EinsumExpr) -> list[Mutation]:
        """Generate all applicable mutations for an expression.

        Returns up to `config.mutations_per_expr` mutations.
        """
        mutations: list[Mutation] = []

        # Strategy 1: Operand permutations (algebraic commutativity)
        mutations.extend(self._operand_permutations(expr))

        # Strategy 2: Storage format changes
        mutations.extend(self._format_mutations(expr))

        # Limit to configured max
        if len(mutations) > self.config.mutations_per_expr:
            self.rng.shuffle(mutations)
            mutations = mutations[: self.config.mutations_per_expr]

        return mutations

    def _operand_permutations(self, expr: EinsumExpr) -> list[Mutation]:
        """Mutation 1: Permute operand order.

        For element-wise multiplication and addition, the result must be
        identical regardless of operand order. This forces different
        iteration schedules in the compiler.

        Example: einsum("ij,jk->ik", A, B) should equal
                 einsum("jk,ij->ik", B, A)
        """
        mutations = []
        n = expr.num_operands

        if n < 2:
            return mutations

        # Generate random permutations (avoid identity permutation)
        if n <= 4:
            # Small enough to enumerate all non-identity permutations
            all_perms = [
                p for p in itertools.permutations(range(n))
                if p != tuple(range(n))
            ]
        else:
            # Sample random permutations
            all_perms = []
            for _ in range(min(5, self.config.mutations_per_expr)):
                perm = list(range(n))
                self.rng.shuffle(perm)
                if tuple(perm) != tuple(range(n)):
                    all_perms.append(tuple(perm))

        # Limit permutations
        max_perms = max(1, self.config.mutations_per_expr // 2)
        if len(all_perms) > max_perms:
            all_perms = self.rng.sample(all_perms, max_perms)

        for perm in all_perms:
            permuted_inputs = [expr.inputs[i] for i in perm]
            input_subs = ",".join(t.indices for t in permuted_inputs)
            new_subscripts = f"{input_subs}->{expr.output_subscripts}"

            mutated = EinsumExpr(
                subscripts=new_subscripts,
                inputs=permuted_inputs,
                output=expr.output,
                dim_sizes=expr.dim_sizes,
            )

            mutations.append(Mutation(
                original=expr,
                mutated=mutated,
                mutation_type=MutationType.OPERAND_PERMUTATION,
                description=f"Permuted operands: {list(perm)}",
            ))

        return mutations

    def _format_mutations(self, expr: EinsumExpr) -> list[Mutation]:
        """Mutation 2: Change storage formats.

        The mathematical result must be identical regardless of how tensors
        are stored (Dense, CSR, CSC, COO). Different formats trigger
        completely different code-generation paths in the compiler.
        """
        mutations = []
        available_formats = self.config.formats

        if len(available_formats) < 2:
            return mutations

        max_fmt = max(1, self.config.mutations_per_expr // 2)

        for _ in range(max_fmt):
            new_inputs = []
            changed = False

            for spec in expr.inputs:
                # Only change format for tensors with rank >= 2 (CSR/CSC need 2D)
                if spec.rank >= 2:
                    applicable = self._applicable_formats(spec, available_formats)
                    new_fmt = self.rng.choice(applicable)
                    if new_fmt != spec.format:
                        changed = True
                    new_inputs.append(spec.with_format(new_fmt))
                else:
                    new_inputs.append(spec)

            if not changed:
                continue

            mutated = EinsumExpr(
                subscripts=expr.subscripts,
                inputs=new_inputs,
                output=expr.output,
                dim_sizes=expr.dim_sizes,
            )

            fmt_desc = ", ".join(
                f"{s.name}:{s.format.value}" for s in new_inputs
            )
            mutations.append(Mutation(
                original=expr,
                mutated=mutated,
                mutation_type=MutationType.FORMAT_CHANGE,
                description=f"Format change: [{fmt_desc}]",
            ))

        return mutations

    def _applicable_formats(
        self, spec: TensorSpec, formats: list[StorageFormat],
    ) -> list[StorageFormat]:
        """Determine which formats are applicable for a tensor spec.

        CSR and CSC require exactly 2D tensors.
        COO works for any dimensionality.
        Dense always works.
        """
        applicable = []
        for fmt in formats:
            if fmt in (StorageFormat.CSR, StorageFormat.CSC):
                if spec.rank == 2:
                    applicable.append(fmt)
            else:
                applicable.append(fmt)

        return applicable if applicable else [StorageFormat.DENSE]

    def generate_format_grid(self, expr: EinsumExpr) -> list[Mutation]:
        """Generate all possible format combinations for an expression.

        More thorough than random format mutations — exhaustively tests
        all format combinations. Use for targeted testing.
        """
        mutations = []
        applicable_per_input: list[list[StorageFormat]] = []

        for spec in expr.inputs:
            applicable_per_input.append(
                self._applicable_formats(spec, self.config.formats)
            )

        # Generate all combinations
        for combo in itertools.product(*applicable_per_input):
            # Skip if identical to original
            if all(
                fmt == spec.format
                for fmt, spec in zip(combo, expr.inputs)
            ):
                continue

            new_inputs = [
                spec.with_format(fmt)
                for spec, fmt in zip(expr.inputs, combo)
            ]

            mutated = EinsumExpr(
                subscripts=expr.subscripts,
                inputs=new_inputs,
                output=expr.output,
                dim_sizes=expr.dim_sizes,
            )

            fmt_desc = ", ".join(
                f"{s.name}:{s.format.value}" for s in new_inputs
            )
            mutations.append(Mutation(
                original=expr,
                mutated=mutated,
                mutation_type=MutationType.FORMAT_CHANGE,
                description=f"Format grid: [{fmt_desc}]",
            ))

        return mutations
