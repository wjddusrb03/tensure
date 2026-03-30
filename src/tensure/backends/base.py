"""Abstract backend interface for tensor compiler testing."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from tensure.models import EinsumExpr, ExecutionResult


class Backend(ABC):
    """Base class for all tensor compiler backends.

    Each backend translates an EinsumExpr + concrete data into
    executable operations and returns results.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this backend."""

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is installed and usable."""

    @abstractmethod
    def execute(
        self,
        expr: EinsumExpr,
        tensors: list[np.ndarray],
        timeout: float = 30.0,
    ) -> ExecutionResult:
        """Execute an einsum expression with concrete tensor data.

        Args:
            expr: The einsum expression to execute
            tensors: Concrete tensor data (dense numpy arrays)
            timeout: Maximum execution time in seconds

        Returns:
            ExecutionResult with output array or error information
        """

    def supports_format(self, ndim: int, format_name: str) -> bool:
        """Check if this backend supports a specific format for given ndim."""
        return True
