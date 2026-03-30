"""pydata/sparse backend for N-dimensional sparse tensor testing.

Tests the pydata/sparse library's handling of sparse tensor operations,
including format conversions and einsum execution.
"""

from __future__ import annotations

import time

import numpy as np

from tensure.backends.base import Backend
from tensure.models import EinsumExpr, ExecutionResult, StorageFormat


class SparseBackend(Backend):
    """pydata/sparse library backend."""

    @property
    def name(self) -> str:
        return "sparse"

    def is_available(self) -> bool:
        try:
            import sparse  # noqa: F401
            return True
        except ImportError:
            return False

    def execute(
        self,
        expr: EinsumExpr,
        tensors: list[np.ndarray],
        timeout: float = 30.0,
    ) -> ExecutionResult:
        """Execute einsum using pydata/sparse.

        Converts dense numpy arrays to sparse format per the TensorSpec,
        then runs the einsum through sparse library operations.
        """
        start = time.perf_counter()

        try:
            import sparse as sp

            # Convert to sparse format per spec
            sparse_tensors = []
            for tensor, spec in zip(tensors, expr.inputs):
                sparse_t = self._to_sparse(tensor, spec.format, sp)
                sparse_tensors.append(sparse_t)

            # Execute einsum — pydata/sparse supports np.einsum protocol
            result = np.einsum(expr.subscripts, *sparse_tensors)

            # Convert result to dense for comparison
            if hasattr(result, "todense"):
                result = result.todense()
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

    def _to_sparse(
        self, array: np.ndarray, fmt: StorageFormat, sp: object,
    ) -> object:
        """Convert a dense numpy array to a sparse format."""
        if fmt == StorageFormat.DENSE:
            return array

        if fmt == StorageFormat.COO:
            return sp.COO.from_numpy(array)

        if fmt in (StorageFormat.CSR, StorageFormat.CSC):
            if array.ndim == 2:
                # Use GCXS (generalized CSR/CSC for pydata/sparse)
                coo = sp.COO.from_numpy(array)
                compressed_axes = (0,) if fmt == StorageFormat.CSR else (1,)
                return coo.asformat("gcxs", compressed_axes=compressed_axes)
            else:
                # CSR/CSC not applicable for non-2D, fall back to COO
                return sp.COO.from_numpy(array)

        return array
