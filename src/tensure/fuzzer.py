"""Main fuzzing engine.

Orchestrates the full TENSURE pipeline:
  1. Generate random einsum expression (constraint-based)
  2. Generate concrete tensor data
  3. Execute on reference backend (NumPy)
  4. Execute on target backends
  5. Differential testing: compare results
  6. Metamorphic mutations + re-execute + compare
  7. Collect and classify bugs
"""

from __future__ import annotations

import random
import time

import numpy as np

from tensure.backends.base import Backend
from tensure.backends.numpy_backend import NumpyBackend
from tensure.generator import EinsumGenerator, validate_einsum
from tensure.models import (
    Bug,
    EinsumExpr,
    ExecutionResult,
    FuzzConfig,
    FuzzStats,
)
from tensure.mutator import Mutator
from tensure.oracle import Oracle
from tensure.tensor_gen import TensorDataGenerator


class Fuzzer:
    """Main TENSURE fuzzing engine."""

    def __init__(
        self,
        config: FuzzConfig,
        backends: list[Backend] | None = None,
    ):
        self.config = config
        self.rng = random.Random(config.seed)

        # Core components
        self.generator = EinsumGenerator(config, self.rng)
        self.tensor_gen = TensorDataGenerator(config, self.rng)
        self.mutator = Mutator(config, self.rng)
        self.oracle = Oracle(config)
        self.stats = FuzzStats()

        # Backends
        self._reference = NumpyBackend()
        self._targets: list[Backend] = []

        if backends:
            for b in backends:
                if b.name == "numpy":
                    continue  # NumPy is always the reference
                if b.is_available():
                    self._targets.append(b)

        # If no external backends, test NumPy optimize=True vs default
        self._test_numpy_optimize = len(self._targets) == 0

    def run(
        self,
        callback=None,  # Called after each iteration: fn(stats)
    ) -> FuzzStats:
        """Run the full fuzzing campaign.

        Returns FuzzStats with all found bugs.
        """
        self.stats = FuzzStats()
        self.stats.start_time = time.time()

        try:
            for i in range(self.config.num_iterations):
                self.stats.total_iterations = i + 1
                self._fuzz_one_iteration()

                if callback:
                    callback(self.stats)

        except KeyboardInterrupt:
            pass
        finally:
            self.stats.end_time = time.time()

        return self.stats

    def _fuzz_one_iteration(self):
        """Execute a single fuzzing iteration."""
        # Step 1: Generate random einsum expression
        expr = self.generator.generate()
        self.stats.expressions_generated += 1

        # Validate (should always pass with constraint-based generator)
        is_valid, error = validate_einsum(expr)
        if not is_valid:
            return

        # Step 2: Generate concrete tensor data
        tensors = self.tensor_gen.generate_for_expr(expr)

        # Step 3: Execute on reference backend
        ref_result = self._reference.execute(
            expr, tensors, self.config.timeout_seconds,
        )
        self.stats.total_executions += 1

        if not ref_result.success:
            return  # Can't use as reference if it fails

        # Step 4: Differential testing against target backends
        for backend in self._targets:
            tgt_result = backend.execute(
                expr, tensors, self.config.timeout_seconds,
            )
            self.stats.total_executions += 1

            bug = self.oracle.compare(ref_result, tgt_result, expr)
            if bug:
                self._record_bug(bug)

        # Step 4b: If no external backends, test NumPy optimize paths
        if self._test_numpy_optimize:
            opt_result = NumpyBackend().execute_optimized(expr, tensors)
            self.stats.total_executions += 1

            bug = self.oracle.compare(ref_result, opt_result, expr)
            if bug:
                self._record_bug(bug)

        # Step 5: Metamorphic mutations
        mutations = self.mutator.mutate(expr)
        self.stats.mutations_generated += len(mutations)

        for mutation in mutations:
            # Re-order tensors for operand permutation
            mutated_tensors = self._get_mutated_tensors(
                tensors, expr, mutation,
            )

            # Execute mutation on reference
            mut_ref = self._reference.execute(
                mutation.mutated, mutated_tensors, self.config.timeout_seconds,
            )
            self.stats.total_executions += 1

            # Compare: original reference vs mutated reference
            # (should be identical for semantics-preserving mutations)
            bug = self.oracle.compare_metamorphic(
                ref_result, mut_ref, expr, mutation,
            )
            if bug:
                self._record_bug(bug)

            # Also test mutations on target backends
            for backend in self._targets:
                mut_tgt = backend.execute(
                    mutation.mutated, mutated_tensors,
                    self.config.timeout_seconds,
                )
                self.stats.total_executions += 1

                bug = self.oracle.compare(ref_result, mut_tgt, expr, mutation)
                if bug:
                    self._record_bug(bug)

    def _get_mutated_tensors(
        self,
        tensors: list[np.ndarray],
        original_expr: EinsumExpr,
        mutation,
    ) -> list[np.ndarray]:
        """Get tensor data matching the mutated expression.

        For operand permutations, reorder the tensors.
        For format changes, return the same tensors (format is metadata).
        """
        from tensure.models import MutationType

        if mutation.mutation_type == MutationType.OPERAND_PERMUTATION:
            # Find the permutation by matching input specs
            perm = []
            for mut_spec in mutation.mutated.inputs:
                for i, orig_spec in enumerate(original_expr.inputs):
                    if (
                        mut_spec.indices == orig_spec.indices
                        and mut_spec.shape == orig_spec.shape
                        and i not in perm
                    ):
                        perm.append(i)
                        break
                else:
                    # Fallback: find by name
                    for i, orig_spec in enumerate(original_expr.inputs):
                        if mut_spec.name == orig_spec.name and i not in perm:
                            perm.append(i)
                            break

            if len(perm) == len(tensors):
                return [tensors[i] for i in perm]

        # For format changes, tensors remain the same (format is metadata)
        return list(tensors)

    def _record_bug(self, bug: Bug):
        """Record a found bug and update statistics."""
        from tensure.models import BugType

        self.stats.bugs.append(bug)

        if bug.bug_type == BugType.CRASH:
            self.stats.crashes += 1
        elif bug.bug_type == BugType.WRONG_RESULT:
            self.stats.wrong_results += 1
        elif bug.bug_type == BugType.TIMEOUT:
            self.stats.timeouts += 1
        elif bug.bug_type == BugType.REJECTION:
            self.stats.rejections += 1

    def fuzz_single(
        self, expr: EinsumExpr, tensors: list[np.ndarray],
    ) -> list[Bug]:
        """Fuzz a single expression (useful for targeted testing)."""
        bugs = []

        ref_result = self._reference.execute(expr, tensors)
        if not ref_result.success:
            return bugs

        for backend in self._targets:
            tgt_result = backend.execute(expr, tensors)
            bug = self.oracle.compare(ref_result, tgt_result, expr)
            if bug:
                bugs.append(bug)

        mutations = self.mutator.mutate(expr)
        for mutation in mutations:
            mutated_tensors = self._get_mutated_tensors(
                tensors, expr, mutation,
            )
            mut_ref = self._reference.execute(mutation.mutated, mutated_tensors)
            bug = self.oracle.compare_metamorphic(
                ref_result, mut_ref, expr, mutation,
            )
            if bug:
                bugs.append(bug)

        return bugs
