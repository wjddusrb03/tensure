"""Test case reducer / minimizer.

Implements delta-debugging-inspired reduction to find the minimal
einsum expression and tensor data that still triggers a bug.
"""

from __future__ import annotations

import random

import numpy as np

from tensure.models import (
    Bug,
    EinsumExpr,
    ExecutionResult,
    FuzzConfig,
    StorageFormat,
    TensorSpec,
)


class Reducer:
    """Minimizes a bug-triggering test case.

    Reduction strategies:
    1. Reduce tensor dimensions (smaller shapes)
    2. Reduce number of operands
    3. Simplify tensor values (toward integers)
    4. Remove unnecessary indices
    """

    def __init__(self, config: FuzzConfig, rng: random.Random | None = None):
        self.config = config
        self.rng = rng or random.Random(config.seed)

    def reduce(
        self,
        bug: Bug,
        execute_fn,  # Callable(expr, tensors) -> (ref_result, tgt_result)
        check_fn,    # Callable(ref_result, tgt_result) -> bool (True = still buggy)
        tensors: list[np.ndarray],
        max_attempts: int = 50,
    ) -> tuple[EinsumExpr, list[np.ndarray]]:
        """Attempt to minimize a bug-triggering test case.

        Returns the smallest (expr, tensors) pair that still triggers the bug.
        """
        current_expr = bug.einsum_expr
        current_tensors = list(tensors)

        # Strategy 1: Shrink dimensions
        current_expr, current_tensors = self._shrink_dimensions(
            current_expr, current_tensors, execute_fn, check_fn, max_attempts,
        )

        # Strategy 2: Simplify values
        current_tensors = self._simplify_values(
            current_expr, current_tensors, execute_fn, check_fn, max_attempts,
        )

        return current_expr, current_tensors

    def _shrink_dimensions(
        self, expr, tensors, execute_fn, check_fn, max_attempts,
    ):
        """Try to reduce dimension sizes while preserving the bug."""
        for _ in range(max_attempts):
            # Pick a random index to shrink
            if not expr.dim_sizes:
                break

            idx = self.rng.choice(list(expr.dim_sizes.keys()))
            current_size = expr.dim_sizes[idx]

            if current_size <= self.config.min_dim_size:
                continue

            new_size = max(self.config.min_dim_size, current_size // 2)
            new_dim_sizes = dict(expr.dim_sizes)
            new_dim_sizes[idx] = new_size

            # Rebuild expression and tensors with new sizes
            try:
                new_expr, new_tensors = self._rebuild_with_sizes(
                    expr, new_dim_sizes,
                )
                ref_result, tgt_result = execute_fn(new_expr, new_tensors)

                if check_fn(ref_result, tgt_result):
                    expr = new_expr
                    tensors = new_tensors
            except Exception:
                continue

        return expr, tensors

    def _simplify_values(
        self, expr, tensors, execute_fn, check_fn, max_attempts,
    ):
        """Try to simplify tensor values while preserving the bug."""
        for _ in range(max_attempts):
            # Try replacing a tensor with simpler values
            tensor_idx = self.rng.randint(0, len(tensors) - 1)
            original = tensors[tensor_idx]

            # Strategy: round to integers
            simplified = np.round(original).astype(np.float64)

            new_tensors = list(tensors)
            new_tensors[tensor_idx] = simplified

            try:
                ref_result, tgt_result = execute_fn(expr, new_tensors)
                if check_fn(ref_result, tgt_result):
                    tensors = new_tensors
            except Exception:
                continue

        return tensors

    def _rebuild_with_sizes(
        self, expr: EinsumExpr, new_dim_sizes: dict[str, int],
    ) -> tuple[EinsumExpr, list[np.ndarray]]:
        """Rebuild an expression and generate new tensors with given sizes."""
        new_inputs = []
        new_tensors = []

        for spec in expr.inputs:
            new_shape = tuple(new_dim_sizes.get(c, s) for c, s in zip(spec.indices, spec.shape))
            new_spec = TensorSpec(
                indices=spec.indices,
                shape=new_shape,
                format=spec.format,
                name=spec.name,
            )
            new_inputs.append(new_spec)
            new_tensors.append(
                np.random.RandomState(42).randn(*new_shape).astype(np.float64)
            )

        output_shape = tuple(
            new_dim_sizes.get(c, s)
            for c, s in zip(expr.output.indices, expr.output.shape)
        )
        new_output = TensorSpec(
            indices=expr.output.indices,
            shape=output_shape,
            name=expr.output.name,
        )

        new_expr = EinsumExpr(
            subscripts=expr.subscripts,
            inputs=new_inputs,
            output=new_output,
            dim_sizes=new_dim_sizes,
        )

        return new_expr, new_tensors
