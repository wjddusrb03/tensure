"""Metamorphic oracle for comparing execution results.

Implements the comparison logic from TENSURE:
- Epsilon-based floating-point tolerance (np.allclose)
- NaN/Inf detection
- Shape mismatch detection
- Bug classification (crash, wrong result, timeout, rejection)
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

from tensure.models import (
    Bug,
    BugType,
    EinsumExpr,
    ExecutionResult,
    FuzzConfig,
    Mutation,
    Severity,
)


class Oracle:
    """Metamorphic oracle for detecting bugs via result comparison."""

    def __init__(self, config: FuzzConfig):
        self.config = config
        self._bug_counter = 0

    def compare(
        self,
        reference: ExecutionResult,
        target: ExecutionResult,
        expr: EinsumExpr,
        mutation: Mutation | None = None,
    ) -> Bug | None:
        """Compare reference result with target result.

        Returns a Bug if a discrepancy is found, None otherwise.

        Bug classification:
        - CRASH: target crashed but reference succeeded
        - WRONG_RESULT: both succeeded but outputs differ beyond tolerance
        - TIMEOUT: target timed out
        - REJECTION: target rejected a valid expression
        """
        # Case 1: Reference failed — cannot determine if target is buggy
        if not reference.success:
            return None

        # Case 2: Target crashed
        if target.crashed:
            return self._make_bug(
                bug_type=BugType.CRASH,
                severity=Severity.CRITICAL,
                backend=target.backend_name,
                expr=expr,
                mutation=mutation,
                reference=reference,
                target=target,
                description=f"Crash: {target.error_type}: {target.error_message}",
            )

        # Case 3: Target timed out
        if target.timed_out:
            return self._make_bug(
                bug_type=BugType.TIMEOUT,
                severity=Severity.MEDIUM,
                backend=target.backend_name,
                expr=expr,
                mutation=mutation,
                reference=reference,
                target=target,
                description=f"Timeout after {target.execution_time_ms:.0f}ms",
            )

        # Case 4: Target rejected the input
        if not target.success and not target.crashed:
            return self._make_bug(
                bug_type=BugType.REJECTION,
                severity=Severity.LOW,
                backend=target.backend_name,
                expr=expr,
                mutation=mutation,
                reference=reference,
                target=target,
                description=f"Rejected: {target.error_message}",
            )

        # Case 5: Both succeeded — compare outputs
        return self._compare_outputs(
            reference, target, expr, mutation,
        )

    def _compare_outputs(
        self,
        reference: ExecutionResult,
        target: ExecutionResult,
        expr: EinsumExpr,
        mutation: Mutation | None,
    ) -> Bug | None:
        """Compare two successful execution results numerically."""
        ref_out = reference.output
        tgt_out = target.output

        if ref_out is None or tgt_out is None:
            return None

        ref_arr = np.asarray(ref_out, dtype=np.float64)
        tgt_arr = np.asarray(tgt_out, dtype=np.float64)

        # Shape mismatch
        if ref_arr.shape != tgt_arr.shape:
            return self._make_bug(
                bug_type=BugType.WRONG_RESULT,
                severity=Severity.HIGH,
                backend=target.backend_name,
                expr=expr,
                mutation=mutation,
                reference=reference,
                target=target,
                description=(
                    f"Shape mismatch: reference {ref_arr.shape} "
                    f"vs target {tgt_arr.shape}"
                ),
            )

        # NaN/Inf check — if reference has none but target does, it's a bug
        ref_finite = np.all(np.isfinite(ref_arr))
        tgt_finite = np.all(np.isfinite(tgt_arr))

        if ref_finite and not tgt_finite:
            nan_count = int(np.sum(np.isnan(tgt_arr)))
            inf_count = int(np.sum(np.isinf(tgt_arr)))
            return self._make_bug(
                bug_type=BugType.WRONG_RESULT,
                severity=Severity.HIGH,
                backend=target.backend_name,
                expr=expr,
                mutation=mutation,
                reference=reference,
                target=target,
                description=(
                    f"Target produced NaN/Inf: {nan_count} NaN, {inf_count} Inf "
                    f"(reference has none)"
                ),
            )

        # Element-wise comparison with tolerance
        if not np.allclose(
            ref_arr, tgt_arr,
            rtol=self.config.rtol,
            atol=self.config.atol,
            equal_nan=True,
        ):
            max_diff = float(np.max(np.abs(ref_arr - tgt_arr)))
            # Compute relative error where reference is nonzero
            with np.errstate(divide="ignore", invalid="ignore"):
                rel_err = np.abs(ref_arr - tgt_arr) / np.maximum(np.abs(ref_arr), 1e-15)
                max_rel_err = float(np.max(rel_err[np.isfinite(rel_err)]))

            severity = (
                Severity.CRITICAL if max_diff > 1.0
                else Severity.HIGH if max_diff > 1e-3
                else Severity.MEDIUM
            )

            return self._make_bug(
                bug_type=BugType.WRONG_RESULT,
                severity=severity,
                backend=target.backend_name,
                expr=expr,
                mutation=mutation,
                reference=reference,
                target=target,
                max_diff=max_diff,
                description=(
                    f"Wrong result: max absolute diff = {max_diff:.2e}, "
                    f"max relative error = {max_rel_err:.2e}"
                ),
            )

        return None

    def compare_metamorphic(
        self,
        original_result: ExecutionResult,
        mutated_result: ExecutionResult,
        expr: EinsumExpr,
        mutation: Mutation,
    ) -> Bug | None:
        """Compare original and mutated execution on the SAME backend.

        For metamorphic testing: if the mutation is semantically equivalent
        (e.g., operand permutation, format change), results must match.
        """
        return self.compare(
            reference=original_result,
            target=mutated_result,
            expr=expr,
            mutation=mutation,
        )

    def _make_bug(
        self,
        bug_type: BugType,
        severity: Severity,
        backend: str,
        expr: EinsumExpr,
        mutation: Mutation | None,
        reference: ExecutionResult,
        target: ExecutionResult,
        max_diff: float = 0.0,
        description: str = "",
    ) -> Bug:
        """Create a Bug with a unique ID."""
        self._bug_counter += 1
        raw = f"{backend}|{expr.subscripts}|{description}|{self._bug_counter}"
        bug_id = f"BUG-{hashlib.sha256(raw.encode()).hexdigest()[:8].upper()}"

        return Bug(
            bug_id=bug_id,
            bug_type=bug_type,
            severity=severity,
            backend=backend,
            einsum_expr=expr,
            mutation=mutation,
            reference_result=reference,
            buggy_result=target,
            max_diff=max_diff,
            description=description,
        )
