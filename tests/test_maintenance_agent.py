
import pytest

from app.services.maintenance_agent import (
    requires_machine_approval,
    create_approval_response,
    requires_data_approval,
    create_data_approval_response,
)


# ==========================================
# 1. MACHINE APPROVAL TESTS
# ==========================================

@pytest.mark.parametrize("query", [
    "Shutdown machine",
    "Stop the CNC",
    "Restart machine",
    "Close incident",
    "Emergency stop",
    "Stop production",
])
def test_machine_approval_required(query):
    assert requires_machine_approval(query) is True


def test_normal_query_does_not_require_machine_approval():
    assert requires_machine_approval(
        "Explain CNC maintenance"
    ) is False


def test_empty_machine_query():
    assert requires_machine_approval("") is False


def test_machine_approval_response():
    result = create_approval_response("Shutdown machine")

    assert result["status"] == "approval_required"
    assert result["requires_approval"] is True
    assert result["approval_status"] == "pending"
    assert result["execution_status"] == "not_executed"
    assert result["approved_by"] is None


# ==========================================
# 2. DESTRUCTIVE DATA APPROVAL TESTS
# ==========================================

@pytest.mark.parametrize("query", [
    "Delete maintenance records",
    "Remove incident history",
    "Drop database table",
    "Erase machine logs",
    "Clear telemetry records",
])
def test_destructive_data_approval(query):
    assert requires_data_approval(query) is True


def test_normal_data_query_does_not_require_approval():
    assert requires_data_approval(
        "Show machine maintenance history"
    ) is False


def test_data_approval_response():
    result = create_data_approval_response(
        "Delete maintenance records"
    )

    assert result["status"] == "approval_required"
    assert result["requires_approval"] is True
    assert result["approval_status"] == "pending"
    assert result["execution_status"] == "not_executed"
    assert result["approved_by"] is None


# ==========================================
# 3. INPUT VALIDATION TESTS
# ==========================================

def test_invalid_machine_query():
    assert requires_machine_approval(None) is False


def test_invalid_data_query():
    assert requires_data_approval(None) is False


def test_whitespace_machine_query():
    assert requires_machine_approval("   ") is False


def test_whitespace_data_query():
    assert requires_data_approval("   ") is False
