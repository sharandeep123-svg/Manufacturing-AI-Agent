
import pytest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

import mysql.connector

from app.tools.telemetry_query import query_machining_data
from app.tools.rag_search import search_maintenance_sops
from app.services import maintenance_agent


# ============================================================
# 1. MYSQL TELEMETRY ERROR HANDLING
# ============================================================

def test_invalid_telemetry_limit():
    result = query_machining_data(limit=0)

    assert result["status"] == "error"
    assert "Limit" in result["message"]


def test_invalid_machine_id():
    result = query_machining_data(machine_id=-999)

    assert result["status"] == "error"
    assert "positive integer" in result["message"]


def test_invalid_temperature_condition():
    result = query_machining_data(
        temperature_condition=float("nan")
    )

    assert result["status"] == "error"
    assert "finite number" in result["message"]


def test_boolean_machine_id_rejected():
    result = query_machining_data(machine_id=True)

    assert result["status"] == "error"


def test_boolean_limit_rejected():
    result = query_machining_data(limit=True)

    assert result["status"] == "error"


@patch("app.tools.telemetry_query.mysql.connector.connect")
def test_mysql_connection_failure(mock_connect):
    mock_connect.side_effect = mysql.connector.Error(
        "Simulated database connection failure"
    )

    result = query_machining_data()

    assert result["status"] == "error"
    assert result["message"] == "MySQL database operation failed."


@patch("app.tools.telemetry_query.mysql.connector.connect")
def test_unexpected_mysql_connection_error(mock_connect):
    mock_connect.side_effect = RuntimeError(
        "Simulated unexpected failure"
    )

    result = query_machining_data()

    assert result["status"] == "error"
    assert "unexpected error" in result["message"].lower()


@patch("app.tools.telemetry_query.mysql.connector.connect")
def test_mysql_not_connected(mock_connect):
    mock_connection = MagicMock()
    mock_connection.is_connected.return_value = False

    mock_connect.return_value = mock_connection

    result = query_machining_data()

    assert result["status"] == "error"
    assert "Could not establish" in result["message"]
    mock_connection.close.assert_called_once()


@patch("app.tools.telemetry_query.mysql.connector.connect")
def test_mysql_query_execution_failure(mock_connect):
    mock_connection = MagicMock()
    mock_connection.is_connected.return_value = True

    mock_cursor = MagicMock()
    mock_cursor.execute.side_effect = mysql.connector.Error(
        "Simulated SQL execution failure"
    )

    mock_connection.cursor.return_value = mock_cursor
    mock_connect.return_value = mock_connection

    result = query_machining_data()

    assert result["status"] == "error"
    assert result["message"] == "MySQL database operation failed."

    mock_cursor.close.assert_called_once()
    mock_connection.close.assert_called_once()


# ============================================================
# 2. FAISS / RAG ERROR HANDLING
# ============================================================

def test_empty_sop_query():
    result = search_maintenance_sops("")

    assert result["status"] == "error"
    assert "empty" in result["message"].lower()


def test_invalid_sop_search_limit():
    result = search_maintenance_sops(
        "CNC overheating",
        k=0
    )

    assert result["status"] == "error"
    assert "positive integer" in result["message"]


def test_boolean_sop_search_limit():
    result = search_maintenance_sops(
        "CNC overheating",
        k=True
    )

    assert result["status"] == "error"


def test_unknown_sop_source():
    result = search_maintenance_sops(
        "CNC overheating",
        source="unknown_sop.txt"
    )

    assert result["status"] == "error"
    assert "Unknown SOP source" in result["message"]


@patch("app.tools.rag_search.get_or_create_vector_store")
def test_faiss_vector_store_failure(mock_store):
    mock_store.side_effect = RuntimeError(
        "Simulated FAISS loading failure"
    )

    result = search_maintenance_sops(
        "CNC overheating"
    )

    assert result["status"] == "error"
    assert "SOP search failed" in result["message"]


@patch("app.tools.rag_search.get_or_create_vector_store")
def test_empty_faiss_vector_store(mock_store):
    fake_store = MagicMock()
    fake_store.index.ntotal = 0

    mock_store.return_value = fake_store

    result = search_maintenance_sops(
        "CNC overheating"
    )

    assert result["status"] == "error"
    assert "empty" in result["message"].lower()


@patch("app.tools.rag_search.get_or_create_vector_store")
def test_faiss_similarity_search_failure(mock_store):
    fake_store = MagicMock()
    fake_store.index.ntotal = 10

    fake_store.similarity_search.side_effect = RuntimeError(
        "Simulated similarity search failure"
    )

    mock_store.return_value = fake_store

    result = search_maintenance_sops(
        "CNC overheating"
    )

    assert result["status"] == "error"
    assert "SOP search failed" in result["message"]


@patch("app.tools.rag_search.get_or_create_vector_store")
def test_no_relevant_sop_results(mock_store):
    fake_store = MagicMock()
    fake_store.index.ntotal = 10
    fake_store.similarity_search.return_value = []

    mock_store.return_value = fake_store

    result = search_maintenance_sops(
        "Unrelated question"
    )

    assert result["status"] == "success"
    assert result["result_count"] == 0
    assert result["results"] == []


# ============================================================
# 3. MAINTENANCE AGENT ERROR HANDLING
# ============================================================

def test_empty_maintenance_query():
    result = maintenance_agent.generate_maintenance_response(
        ""
    )

    assert result["status"] == "error"
    assert "valid maintenance question" in result["message"]


@patch("app.services.maintenance_agent.search_maintenance_sops")
def test_sop_retrieval_failure(mock_search):
    mock_search.return_value = {
        "status": "error",
        "message": "Simulated SOP retrieval failure",
        "results": [],
    }

    result = maintenance_agent.generate_maintenance_response(
        "Explain CNC overheating"
    )

    assert result["status"] == "error"
    assert "SOP retrieval failed" in result["message"]


@patch("app.services.maintenance_agent.search_maintenance_sops")
def test_sop_retrieval_exception(mock_search):
    mock_search.side_effect = RuntimeError(
        "Simulated SOP exception"
    )

    result = maintenance_agent.generate_maintenance_response(
        "Explain CNC overheating"
    )

    assert result["status"] == "error"
    assert "Unable to retrieve" in result["message"]


@patch("app.services.maintenance_agent.get_llm")
@patch("app.services.maintenance_agent.search_maintenance_sops")
def test_groq_initialization_failure(mock_search, mock_llm):
    mock_search.return_value = {
        "status": "success",
        "results": [
            {
                "source": "cnc_overheating.txt",
                "content": "Check cooling system."
            }
        ],
    }

    mock_llm.side_effect = ValueError(
        "Simulated Groq initialization failure"
    )

    with patch(
        "app.services.maintenance_agent.format_search_results",
        return_value="SOP context"
    ):

        result = maintenance_agent.generate_maintenance_response(
            "Explain CNC overheating"
        )

    assert result["status"] == "error"
    assert "language model" in result["message"]


@patch("app.services.maintenance_agent.get_llm")
@patch("app.services.maintenance_agent.search_maintenance_sops")
def test_groq_generation_failure(mock_search, mock_llm):
    mock_search.return_value = {
        "status": "success",
        "results": [
            {
                "source": "cnc_overheating.txt",
                "content": "Check cooling system."
            }
        ],
    }

    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = RuntimeError(
        "Simulated Groq API failure"
    )

    mock_llm.return_value = fake_llm

    with patch(
        "app.services.maintenance_agent.format_search_results",
        return_value="SOP context"
    ):

        result = maintenance_agent.generate_maintenance_response(
            "Explain CNC overheating"
        )

    assert result["status"] == "error"
    assert "generation failed" in result["message"]


@patch("app.services.maintenance_agent.get_llm")
@patch("app.services.maintenance_agent.search_maintenance_sops")
def test_empty_ai_response(mock_search, mock_llm):
    mock_search.return_value = {
        "status": "success",
        "results": [
            {
                "source": "cnc_overheating.txt",
                "content": "Check cooling system."
            }
        ],
    }

    fake_llm = MagicMock()
    fake_llm.invoke.return_value.content = ""

    mock_llm.return_value = fake_llm

    with patch(
        "app.services.maintenance_agent.format_search_results",
        return_value="SOP context"
    ):

        result = maintenance_agent.generate_maintenance_response(
            "Explain CNC overheating"
        )

    assert result["status"] == "error"
    assert "empty response" in result["message"].lower()


# ============================================================
# 4. RESOURCE CLEANUP VALIDATION
# ============================================================

@patch("app.tools.telemetry_query.mysql.connector.connect")
def test_mysql_resources_closed_after_success(mock_connect):
    mock_connection = MagicMock()
    mock_connection.is_connected.return_value = True

    mock_cursor = MagicMock()
    mock_cursor.fetchall.return_value = [
        {"Run_ID": 1, "Tool_ID": 81}
    ]

    mock_connection.cursor.return_value = mock_cursor
    mock_connect.return_value = mock_connection

    result = query_machining_data(machine_id=81)

    assert result["status"] == "success"
    assert result["total_records_returned"] == 1

    mock_cursor.close.assert_called_once()
    mock_connection.close.assert_called_once()
