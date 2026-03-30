"""Tests for core data models."""

import time
import pytest
from tensure.models import (
    StorageFormat, BugType, Severity, MutationType,
    TensorSpec, EinsumExpr, ExecutionResult, Bug,
    FuzzConfig, FuzzStats, Mutation,
)
import numpy as np


# ══════════════════════════════════════════════════════════════════
# TensorSpec
# ══════════════════════════════════════════════════════════════════

class TestTensorSpec:
    def test_rank(self):
        spec = TensorSpec(indices="ijk", shape=(2, 3, 4))
        assert spec.rank == 3

    def test_rank_scalar(self):
        spec = TensorSpec(indices="", shape=())
        assert spec.rank == 0

    def test_with_format(self):
        spec = TensorSpec(indices="ij", shape=(3, 4), format=StorageFormat.DENSE)
        new = spec.with_format(StorageFormat.CSR)
        assert new.format == StorageFormat.CSR
        assert new.indices == "ij"
        assert new.shape == (3, 4)
        assert spec.format == StorageFormat.DENSE  # Original unchanged

    def test_name(self):
        spec = TensorSpec(indices="ij", shape=(3, 4), name="A")
        assert spec.name == "A"


# ══════════════════════════════════════════════════════════════════
# EinsumExpr
# ══════════════════════════════════════════════════════════════════

class TestEinsumExpr:
    def _make_matmul(self):
        return EinsumExpr(
            subscripts="ij,jk->ik",
            inputs=[
                TensorSpec("ij", (3, 4), name="A"),
                TensorSpec("jk", (4, 5), name="B"),
            ],
            output=TensorSpec("ik", (3, 5)),
            dim_sizes={"i": 3, "j": 4, "k": 5},
        )

    def test_input_subscripts(self):
        expr = self._make_matmul()
        assert expr.input_subscripts == ["ij", "jk"]

    def test_output_subscripts(self):
        expr = self._make_matmul()
        assert expr.output_subscripts == "ik"

    def test_contraction_indices(self):
        expr = self._make_matmul()
        assert expr.contraction_indices == {"j"}

    def test_free_indices(self):
        expr = self._make_matmul()
        assert expr.free_indices == {"i", "k"}

    def test_num_operands(self):
        expr = self._make_matmul()
        assert expr.num_operands == 2

    def test_scalar_output(self):
        expr = EinsumExpr(
            subscripts="ij,ij->",
            inputs=[
                TensorSpec("ij", (3, 4)),
                TensorSpec("ij", (3, 4)),
            ],
            output=TensorSpec("", ()),
            dim_sizes={"i": 3, "j": 4},
        )
        assert expr.contraction_indices == {"i", "j"}
        assert expr.free_indices == set()

    def test_to_dict(self):
        expr = self._make_matmul()
        d = expr.to_dict()
        assert d["subscripts"] == "ij,jk->ik"
        assert len(d["inputs"]) == 2
        assert d["dim_sizes"]["j"] == 4

    def test_uid_deterministic(self):
        e1 = self._make_matmul()
        e2 = self._make_matmul()
        assert e1.uid == e2.uid

    def test_uid_different(self):
        e1 = self._make_matmul()
        e2 = EinsumExpr(
            subscripts="ij,jk->ik",
            inputs=[TensorSpec("ij", (5, 6)), TensorSpec("jk", (6, 7))],
            output=TensorSpec("ik", (5, 7)),
            dim_sizes={"i": 5, "j": 6, "k": 7},
        )
        assert e1.uid != e2.uid

    def test_no_contraction(self):
        """Element-wise: all indices in output."""
        expr = EinsumExpr(
            subscripts="ij,ij->ij",
            inputs=[TensorSpec("ij", (3, 4)), TensorSpec("ij", (3, 4))],
            output=TensorSpec("ij", (3, 4)),
            dim_sizes={"i": 3, "j": 4},
        )
        assert expr.contraction_indices == set()


# ══════════════════════════════════════════════════════════════════
# ExecutionResult
# ══════════════════════════════════════════════════════════════════

class TestExecutionResult:
    def test_success(self):
        r = ExecutionResult(backend_name="numpy", output=np.array([1, 2]))
        assert r.success
        assert not r.crashed
        assert not r.timed_out

    def test_crashed(self):
        r = ExecutionResult(
            backend_name="taco", success=False,
            error_message="Segfault", error_type="SegmentationFault",
        )
        assert r.crashed
        assert not r.timed_out

    def test_timed_out(self):
        r = ExecutionResult(
            backend_name="taco", success=False,
            error_message="Execution timeout exceeded",
        )
        assert r.timed_out


# ══════════════════════════════════════════════════════════════════
# FuzzConfig
# ══════════════════════════════════════════════════════════════════

class TestFuzzConfig:
    def test_defaults(self):
        c = FuzzConfig()
        assert c.max_operands == 4
        assert c.max_rank == 4
        assert c.num_iterations == 1000
        assert len(c.formats) == 4

    def test_custom(self):
        c = FuzzConfig(max_operands=8, seed=42)
        assert c.max_operands == 8
        assert c.seed == 42


# ══════════════════════════════════════════════════════════════════
# FuzzStats
# ══════════════════════════════════════════════════════════════════

class TestFuzzStats:
    def test_total_bugs(self):
        s = FuzzStats(crashes=3, wrong_results=5)
        assert s.total_bugs == 8

    def test_defect_rate_zero_executions(self):
        s = FuzzStats()
        assert s.defect_rate == 0.0

    def test_defect_rate(self):
        s = FuzzStats(total_executions=100, crashes=10, wrong_results=5)
        assert s.defect_rate == pytest.approx(0.15)

    def test_duration(self):
        s = FuzzStats(start_time=100.0, end_time=110.0)
        assert s.duration_seconds == pytest.approx(10.0)

    def test_to_dict(self):
        s = FuzzStats(total_iterations=50, crashes=2)
        d = s.to_dict()
        assert d["total_iterations"] == 50
        assert d["crashes"] == 2
        assert "bugs" in d


# ══════════════════════════════════════════════════════════════════
# Enums
# ══════════════════════════════════════════════════════════════════

class TestEnums:
    def test_storage_formats(self):
        assert len(StorageFormat) == 4
        assert StorageFormat.DENSE.value == "dense"

    def test_bug_types(self):
        assert len(BugType) == 4
        assert BugType.CRASH.value == "crash"

    def test_severity_levels(self):
        assert len(Severity) == 4

    def test_mutation_types(self):
        assert len(MutationType) == 5

    def test_format_values(self):
        assert StorageFormat.CSR.value == "csr"
        assert StorageFormat.CSC.value == "csc"
        assert StorageFormat.COO.value == "coo"
