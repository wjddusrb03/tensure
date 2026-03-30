"""opt_einsum backend for testing contraction path optimization.

opt_einsum finds optimal contraction order for multi-operand einsums.
Different contraction paths should produce identical results — any
divergence indicates a bug.
"""

from __future__ import annotations

import time

import numpy as np

from tensure.backends.base import Backend
from tensure.models import EinsumExpr, ExecutionResult


class OptEinsumBackend(Backend):
    """opt_einsum library backend."""

    @property
    def name(self) -> str:
        return "opt_einsum"

    def is_available(self) -> bool:
        try:
            import opt_einsum  # noqa: F401
            return True
        except ImportError:
            return False

    def execute(
        self,
        expr: EinsumExpr,
        tensors: list[np.ndarray],
        timeout: float = 30.0,
    ) -> ExecutionResult:
        """Execute einsum using opt_einsum with optimized contraction."""
        start = time.perf_counter()

        try:
            import opt_einsum

            result = opt_einsum.contract(expr.subscripts, *tensors)
            result = np.asarray(result, dtype=np.float64)
            elapsed = (time.perf_counter() - start) * 1000

            return ExecutionResult(
                backend_name=self.name,
                output=result,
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

    def execute_with_path(
        self,
        expr: EinsumExpr,
        tensors: list[np.ndarray],
        optimize: str = "greedy",
    ) -> ExecutionResult:
        """Execute with a specific contraction path strategy.

        Strategies: 'greedy', 'optimal', 'branch-all', 'branch-2', 'auto'
        """
        start = time.perf_counter()

        try:
            import opt_einsum

            result = opt_einsum.contract(
                expr.subscripts, *tensors, optimize=optimize,
            )
            result = np.asarray(result, dtype=np.float64)
            elapsed = (time.perf_counter() - start) * 1000

            return ExecutionResult(
                backend_name=f"{self.name}_{optimize}",
                output=result,
                success=True,
                execution_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ExecutionResult(
                backend_name=f"{self.name}_{optimize}",
                output=None,
                success=False,
                error_message=str(e),
                error_type=type(e).__name__,
                execution_time_ms=elapsed,
            )
