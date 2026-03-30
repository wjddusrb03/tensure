"""Constraint-based einsum expression generator.

Implements Algorithm 3 from TENSURE (NDSS Fuzzing Workshop 2026):
  1. Assign random indices to N input tensors
  2. Choose output indices as subset of used indices
  3. Ensure every contraction index appears in >= 2 inputs
  4. Assign dimension sizes per unique index
  5. Construct the final einsum expression

Achieves 100% semantic validity (vs ~3.3% for grammar-based fuzzers).
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass

from tensure.models import (
    EinsumExpr,
    FuzzConfig,
    StorageFormat,
    TensorSpec,
)

# Available index labels
INDEX_POOL = list(string.ascii_lowercase[:26])


@dataclass
class GeneratorStats:
    """Statistics from the generator."""
    total_generated: int = 0
    total_invalid: int = 0  # Should always be 0 with constraint-based approach


class EinsumGenerator:
    """Constraint-based einsum expression generator.

    Generates random but guaranteed-valid einsum expressions by treating
    the generation as a constraint satisfaction problem.
    """

    def __init__(self, config: FuzzConfig, rng: random.Random | None = None):
        self.config = config
        self.rng = rng or random.Random(config.seed)
        self.stats = GeneratorStats()
        self._index_pool = INDEX_POOL[: config.index_pool_size]

    def generate(self) -> EinsumExpr:
        """Generate a single random valid einsum expression.

        Algorithm (from TENSURE paper):
        1. Choose number of operands N in [2, max_operands]
        2. For each operand, choose rank in [1, max_rank] and assign random indices
        3. Choose output indices from the set of all used indices
        4. Enforce constraint: every contraction index appears in >= 2 inputs
        5. Assign a concrete dimension size to each unique index
        6. Construct EinsumExpr
        """
        # Step 1: Number of operands
        num_operands = self.rng.randint(2, self.config.max_operands)

        # Step 2: Assign random indices to each input tensor
        input_indices_list: list[list[str]] = []
        all_indices_used: set[str] = set()

        for _ in range(num_operands):
            rank = self.rng.randint(1, self.config.max_rank)
            # Choose indices (allowing repeats across tensors for contraction)
            indices = [self.rng.choice(self._index_pool) for _ in range(rank)]
            # Remove duplicate indices within the same tensor
            indices = list(dict.fromkeys(indices))
            if not indices:
                indices = [self.rng.choice(self._index_pool)]
            input_indices_list.append(indices)
            all_indices_used.update(indices)

        # Step 3: Choose output indices (subset of all used indices)
        all_indices = sorted(all_indices_used)
        if not all_indices:
            all_indices = [self.rng.choice(self._index_pool)]

        # Output must have at least 0 indices (scalar) and at most all indices
        num_output = self.rng.randint(0, len(all_indices))
        output_indices = sorted(
            self.rng.sample(all_indices, num_output),
            key=lambda x: all_indices.index(x),
        )

        # Step 4: Enforce contraction constraint
        # Every contraction index (in inputs but not output) must appear in >= 2 inputs
        contraction_set = all_indices_used - set(output_indices)
        for cidx in contraction_set:
            count = sum(1 for inp in input_indices_list if cidx in inp)
            if count < 2:
                # Inject the contraction index into another random operand
                candidates = [
                    i for i, inp in enumerate(input_indices_list)
                    if cidx not in inp
                ]
                if candidates:
                    # Only inject if it won't exceed max_rank
                    viable = [
                        i for i in candidates
                        if len(input_indices_list[i]) < self.config.max_rank
                    ]
                    if viable:
                        target = self.rng.choice(viable)
                        pos = self.rng.randint(0, len(input_indices_list[target]))
                        input_indices_list[target].insert(pos, cidx)
                    else:
                        # Can't inject without exceeding rank, promote to output
                        output_indices.append(cidx)
                        output_indices = sorted(
                            set(output_indices),
                            key=lambda x: all_indices.index(x) if x in all_indices else 0,
                        )
                        continue
                else:
                    # All operands already have it, or promote to output
                    output_indices.append(cidx)
                    output_indices = sorted(
                        set(output_indices),
                        key=lambda x: all_indices.index(x) if x in all_indices else 0,
                    )

        # Step 5: Assign dimension sizes per unique index
        dim_sizes: dict[str, int] = {}
        for idx in all_indices_used | set(output_indices):
            dim_sizes[idx] = self.rng.randint(
                self.config.min_dim_size, self.config.max_dim_size,
            )

        # Step 6: Construct TensorSpecs
        inputs = []
        for i, idx_list in enumerate(input_indices_list):
            idx_str = "".join(idx_list)
            shape = tuple(dim_sizes[c] for c in idx_list)
            fmt = self.rng.choice(self.config.formats)
            inputs.append(TensorSpec(
                indices=idx_str,
                shape=shape,
                format=fmt,
                name=f"T{i}",
            ))

        output_str = "".join(output_indices)
        output_shape = tuple(dim_sizes[c] for c in output_indices)
        output = TensorSpec(
            indices=output_str,
            shape=output_shape,
            name="out",
        )

        # Build subscripts string: "ij,jk->ik"
        input_subs = ",".join(t.indices for t in inputs)
        subscripts = f"{input_subs}->{output_str}"

        expr = EinsumExpr(
            subscripts=subscripts,
            inputs=inputs,
            output=output,
            dim_sizes=dim_sizes,
        )

        self.stats.total_generated += 1
        return expr

    def generate_batch(self, n: int) -> list[EinsumExpr]:
        """Generate a batch of valid einsum expressions."""
        return [self.generate() for _ in range(n)]

    def generate_targeted(
        self,
        min_operands: int = 2,
        max_operands: int | None = None,
        min_rank: int = 1,
        max_rank: int | None = None,
        require_contraction: bool = False,
        require_scalar_output: bool = False,
    ) -> EinsumExpr:
        """Generate an expression with specific characteristics.

        Useful for targeted testing of specific compiler features.
        """
        max_operands = max_operands or self.config.max_operands
        max_rank = max_rank or self.config.max_rank

        for _ in range(100):  # Max attempts
            expr = self.generate()

            if expr.num_operands < min_operands or expr.num_operands > max_operands:
                continue
            if any(t.rank < min_rank or t.rank > max_rank for t in expr.inputs):
                continue
            if require_contraction and not expr.contraction_indices:
                continue
            if require_scalar_output and expr.output.rank != 0:
                continue

            return expr

        # Fallback: return any valid expression
        return self.generate()


def validate_einsum(expr: EinsumExpr) -> tuple[bool, str]:
    """Validate an einsum expression for correctness.

    Checks:
    1. Subscripts parse correctly
    2. Number of operands matches subscripts
    3. Dimension sizes are consistent across indices
    4. Contraction indices appear in >= 2 inputs
    5. Output indices are a subset of input indices

    Returns:
        (is_valid, error_message)
    """
    # Parse subscripts
    if "->" not in expr.subscripts:
        return False, "Missing '->' in subscripts"

    parts = expr.subscripts.split("->")
    if len(parts) != 2:
        return False, "Invalid subscripts format"

    input_subs = parts[0].split(",")
    output_sub = parts[1]

    # Check operand count
    if len(input_subs) != len(expr.inputs):
        return False, f"Operand count mismatch: {len(input_subs)} vs {len(expr.inputs)}"

    # Check index-shape consistency
    for sub, spec in zip(input_subs, expr.inputs):
        if len(sub) != spec.rank:
            return False, f"Rank mismatch for {spec.name}: '{sub}' has {len(sub)} indices but shape has {spec.rank} dims"

        for char, size in zip(sub, spec.shape):
            if char in expr.dim_sizes and expr.dim_sizes[char] != size:
                return False, f"Dimension mismatch for index '{char}': {expr.dim_sizes[char]} vs {size}"

    # Check output indices are subset of all input indices
    all_input_indices = set()
    for sub in input_subs:
        all_input_indices.update(sub)

    for char in output_sub:
        if char not in all_input_indices:
            return False, f"Output index '{char}' not found in any input"

    # Check contraction indices appear in >= 2 inputs
    contraction = all_input_indices - set(output_sub)
    for cidx in contraction:
        count = sum(1 for sub in input_subs if cidx in sub)
        if count < 2:
            return False, f"Contraction index '{cidx}' appears in only {count} input(s)"

    return True, ""
