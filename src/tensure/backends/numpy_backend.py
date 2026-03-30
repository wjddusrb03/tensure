"""NumPy reference backend.

Uses np.einsum as the ground-truth reference oracle.
Always available since NumPy is a core dependency.
"""

from __future__ import annotations

import time

import numpy as np

from tensure.backends.base import Backend
from tensure.models import EinsumExpr, ExecutionResult


class NumpyBackend(Backend):
    """NumPy einsum reference backend."""

    @property
    def name(self) -> str:
        return "numpy"

    def is_available(self) -> bool:
        return True

    def execute(
        self,
        expr: EinsumExpr,
        tensors: list[np.ndarray],
        timeout: float = 30.0,
    ) -> ExecutionResult:
        """Execute einsum using numpy.einsum.

        This is the reference implementation — its results are treated
        as ground truth for differential testing.
        """
        start = time.perf_counter()

        try:
            result = np.einsum(expr.subscripts, *tensors)
            elapsed = (time.perf_counter() - start) * 1000

            return ExecutionResult(
                backend_name=self.name,
                output=np.asarray(result, dtype=np.float64),
                success=True,
                execution_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ExecutionResult(
                backend_name=self.name,
                output=None,
                success=False,
                error_message=str(e),
                error_type=type(e).__name__,
                execution_time_ms=elapsed,
            )

    def execute_optimized(
        self,
        expr: EinsumExpr,
        tensors: list[np.ndarray],
    ) -> ExecutionResult:
        """Execute with optimize=True (different contraction path)."""
        start = time.perf_counter()

        try:
            result = np.einsum(expr.subscripts, *tensors, optimize=True)
            elapsed = (time.perf_counter() - start) * 1000

            return ExecutionResult(
                backend_name=f"{self.name}_optimized",
                output=np.asarray(result, dtype=np.float64),
                success=True,
                execution_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ExecutionResult(
                backend_name=f"{self.name}_optimized",
                output=None,
                success=False,
                error_message=str(e),
                error_type=type(e).__name__,
                execution_time_ms=elapsed,
            )
