"""Core data models for TENSURE fuzzer."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ══════════════════════════════════════════════════════════════════
# Enums
# ══════════════════════════════════════════════════════════════════

class StorageFormat(Enum):
    """Sparse tensor storage formats."""
    DENSE = "dense"
    CSR = "csr"
    CSC = "csc"
    COO = "coo"


class BugType(Enum):
    """Classification of detected bugs."""
    CRASH = "crash"              # Segfault, exception, abort
    WRONG_RESULT = "wrong_result"  # Silent miscompilation
    TIMEOUT = "timeout"          # Hangs or exceeds time limit
    REJECTION = "rejection"      # Compiler rejects valid input (STC-NA)


class Severity(Enum):
    """Bug severity level."""
    CRITICAL = "critical"    # Crash or wrong result in basic operations
    HIGH = "high"            # Wrong result in complex operations
    MEDIUM = "medium"        # Timeout or rejection
    LOW = "low"              # Minor inconsistency


# ══════════════════════════════════════════════════════════════════
# Einsum Expression
# ══════════════════════════════════════════════════════════════════

@dataclass
class TensorSpec:
    """Specification of a single tensor in an einsum expression."""
    indices: str              # e.g., "ij"
    shape: tuple[int, ...]    # e.g., (4, 5)
    format: StorageFormat = StorageFormat.DENSE
    name: str = ""

    @property
    def rank(self) -> int:
        return len(self.indices)

    def with_format(self, fmt: StorageFormat) -> TensorSpec:
        """Return a copy with a different storage format."""
        return TensorSpec(
            indices=self.indices,
            shape=self.shape,
            format=fmt,
            name=self.name,
        )


@dataclass
class EinsumExpr:
    """A complete einsum expression with tensor specifications.

    Example: A[i,k] = B[i,j] * C[j,k]
    -> subscripts = "ij,jk->ik"
    -> inputs = [TensorSpec("ij", (4,5)), TensorSpec("jk", (5,3))]
    -> output = TensorSpec("ik", (4,3))
    """
    subscripts: str                      # e.g., "ij,jk->ik"
    inputs: list[TensorSpec]             # Input tensor specs
    output: TensorSpec                   # Output tensor spec
    dim_sizes: dict[str, int] = field(default_factory=dict)  # index -> size

    @property
    def input_subscripts(self) -> list[str]:
        """Get individual input subscript strings."""
        lhs = self.subscripts.split("->")[0]
        return lhs.split(",")

    @property
    def output_subscripts(self) -> str:
        """Get output subscript string."""
        return self.subscripts.split("->")[1]

    @property
    def contraction_indices(self) -> set[str]:
        """Indices that are summed over (in inputs but not output)."""
        all_input = set()
        for spec in self.inputs:
            all_input.update(spec.indices)
        return all_input - set(self.output.indices)

    @property
    def free_indices(self) -> set[str]:
        """Indices that appear in the output."""
        return set(self.output.indices)

    @property
    def num_operands(self) -> int:
        return len(self.inputs)

    def to_dict(self) -> dict:
        return {
            "subscripts": self.subscripts,
            "inputs": [
                {
                    "indices": t.indices, "shape": list(t.shape),
                    "format": t.format.value, "name": t.name,
                }
                for t in self.inputs
            ],
            "output": {
                "indices": self.output.indices,
                "shape": list(self.output.shape),
            },
            "dim_sizes": self.dim_sizes,
        }

    @property
    def uid(self) -> str:
        """Unique identifier based on expression content."""
        raw = f"{self.subscripts}|{self.dim_sizes}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]


# ══════════════════════════════════════════════════════════════════
# Mutation
# ══════════════════════════════════════════════════════════════════

class MutationType(Enum):
    """Types of metamorphic mutations."""
    OPERAND_PERMUTATION = "operand_permutation"     # Algebraic commutativity
    FORMAT_CHANGE = "format_change"                 # Storage format heterogeneity
    IDENTITY_AUGMENTATION = "identity_augmentation" # A * I = A
    TRANSPOSE_RELATION = "transpose_relation"       # (A*B)^T = B^T * A^T
    SCALAR_FACTORING = "scalar_factoring"           # s*(A*B) = (s*A)*B


@dataclass
class Mutation:
    """A metamorphic mutation of an einsum expression."""
    original: EinsumExpr
    mutated: EinsumExpr
    mutation_type: MutationType
    description: str


# ══════════════════════════════════════════════════════════════════
# Execution & Bug Report
# ══════════════════════════════════════════════════════════════════

@dataclass
class ExecutionResult:
    """Result of executing an einsum expression on a backend."""
    backend_name: str
    output: Any = None             # numpy array or None on failure
    success: bool = True
    error_message: str = ""
    error_type: str = ""           # Exception class name
    execution_time_ms: float = 0.0

    @property
    def crashed(self) -> bool:
        return not self.success and self.error_type != ""

    @property
    def timed_out(self) -> bool:
        return not self.success and "timeout" in self.error_message.lower()


@dataclass
class Bug:
    """A detected bug in a tensor compiler."""
    bug_id: str
    bug_type: BugType
    severity: Severity
    backend: str
    einsum_expr: EinsumExpr
    mutation: Mutation | None = None
    reference_result: ExecutionResult | None = None
    buggy_result: ExecutionResult | None = None
    max_diff: float = 0.0           # Maximum element-wise difference
    description: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "bug_id": self.bug_id,
            "bug_type": self.bug_type.value,
            "severity": self.severity.value,
            "backend": self.backend,
            "einsum": self.einsum_expr.subscripts,
            "dim_sizes": self.einsum_expr.dim_sizes,
            "max_diff": self.max_diff,
            "description": self.description,
            "mutation_type": self.mutation.mutation_type.value if self.mutation else None,
            "error_message": self.buggy_result.error_message if self.buggy_result else "",
        }


# ══════════════════════════════════════════════════════════════════
# Fuzzing Campaign
# ══════════════════════════════════════════════════════════════════

@dataclass
class FuzzConfig:
    """Configuration for a fuzzing campaign."""
    # Generation parameters
    max_operands: int = 4          # Maximum number of input tensors
    max_rank: int = 4              # Maximum tensor rank (dimensions)
    max_dim_size: int = 10         # Maximum size per dimension
    min_dim_size: int = 2          # Minimum size per dimension
    index_pool_size: int = 8       # Number of distinct indices available
    sparsity_range: tuple[float, float] = (0.01, 0.5)  # Density range

    # Fuzzing parameters
    num_iterations: int = 1000     # Number of fuzzing iterations
    timeout_seconds: float = 30.0  # Per-execution timeout
    seed: int | None = None        # Random seed for reproducibility

    # Oracle parameters
    rtol: float = 1e-5             # Relative tolerance for comparison
    atol: float = 1e-8             # Absolute tolerance for comparison

    # Mutation parameters
    mutations_per_expr: int = 5    # Number of mutations per expression
    formats: list[StorageFormat] = field(
        default_factory=lambda: list(StorageFormat)
    )

    # Backend selection
    backends: list[str] = field(
        default_factory=lambda: ["numpy"]
    )
    reference_backend: str = "numpy"


@dataclass
class FuzzStats:
    """Statistics from a fuzzing campaign."""
    total_iterations: int = 0
    total_executions: int = 0
    expressions_generated: int = 0
    mutations_generated: int = 0
    crashes: int = 0
    wrong_results: int = 0
    timeouts: int = 0
    rejections: int = 0
    start_time: float = field(default_factory=time.time)
    end_time: float = 0.0
    bugs: list[Bug] = field(default_factory=list)

    @property
    def total_bugs(self) -> int:
        return self.crashes + self.wrong_results

    @property
    def defect_rate(self) -> float:
        if self.total_executions == 0:
            return 0.0
        return self.total_bugs / self.total_executions

    @property
    def duration_seconds(self) -> float:
        end = self.end_time if self.end_time > 0 else time.time()
        return end - self.start_time

    def to_dict(self) -> dict:
        return {
            "total_iterations": self.total_iterations,
            "total_executions": self.total_executions,
            "expressions_generated": self.expressions_generated,
            "mutations_generated": self.mutations_generated,
            "crashes": self.crashes,
            "wrong_results": self.wrong_results,
            "timeouts": self.timeouts,
            "rejections": self.rejections,
            "total_bugs": self.total_bugs,
            "defect_rate": f"{self.defect_rate:.1%}",
            "duration_seconds": round(self.duration_seconds, 2),
            "bugs": [b.to_dict() for b in self.bugs],
        }
