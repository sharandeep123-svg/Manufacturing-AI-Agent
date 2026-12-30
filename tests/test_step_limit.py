
from app.config import MAX_AGENT_STEPS
from app.graph import (
    validate_query,
    extract_machine_id,
    detect_intent,
    check_step_limit,
    build_agent_graph,
)


def test_max_agent_steps_configuration():
    assert MAX_AGENT_STEPS == 5


def test_initial_step_count():
    state = {
        "user_query": "Analyze CNC overheating",
        "steps": 0,
    }

    result = validate_query(state)

    assert result["steps"] == 1


def test_step_count_increments():
    state = {
        "user_query": "Analyze CNC overheating",
        "steps": 1,
    }

    result = detect_intent(state)

    assert result["steps"] == 2


def test_machine_id_extraction_increments_steps():
    state = {
        "user_query": "Analyze machine 81 overheating",
        "steps": 2,
    }

    result = extract_machine_id(state)

    assert result["machine_id"] == "81"
    assert result["steps"] == 3


def test_existing_machine_id_still_increments_steps():
    state = {
        "user_query": "Analyze CNC overheating",
        "machine_id": "81",
        "steps": 2,
    }

    result = extract_machine_id(state)

    assert result["steps"] == 3


def test_step_limit_guard_allows_execution_below_limit():
    state = {
        "steps": MAX_AGENT_STEPS - 1,
    }

    result = check_step_limit(state)

    assert result == {}


def test_step_limit_guard_blocks_at_maximum():
    state = {
        "steps": MAX_AGENT_STEPS,
    }

    result = check_step_limit(state)

    assert "error" in result
    assert str(MAX_AGENT_STEPS) in result["error"]


def test_step_limit_guard_blocks_above_maximum():
    state = {
        "steps": MAX_AGENT_STEPS + 1,
    }

    result = check_step_limit(state)

    assert "error" in result


def test_step_limit_guard_preserves_step_count():
    state = {
        "steps": MAX_AGENT_STEPS,
    }

    result = check_step_limit(state)

    assert result["steps"] == MAX_AGENT_STEPS


def test_graph_builds_successfully():
    graph = build_agent_graph()

    assert graph is not None


def test_invalid_query_stops_after_validation():
    graph = build_agent_graph()

    result = graph.invoke({
        "messages": [],
        "user_query": "",
        "machine_id": None,
        "intent": None,
        "error": None,
        "steps": 0,
    })

    assert result["intent"] == "invalid"
    assert result["steps"] == 1
    assert result["error"] is not None
