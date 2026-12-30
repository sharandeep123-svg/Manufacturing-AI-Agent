
import re
from typing import Literal, Optional

from langgraph.graph import StateGraph, START, END

from app.state import AgentState
from app.agent import generate_maintenance_response
from app.config import MAX_AGENT_STEPS


# ============================================================
# 1. STEP LIMIT VALIDATION
# ============================================================

def check_step_limit(state: AgentState) -> dict:
    """
    Check whether the configured maximum agent steps
    have been reached.
    """

    current_steps = state.get("steps", 0)

    if current_steps >= MAX_AGENT_STEPS:
        return {
            "error": (
                f"Maximum agent step limit of "
                f"{MAX_AGENT_STEPS} reached."
            ),
            "steps": current_steps,
        }

    return {}


def route_after_step(
    state: AgentState,
) -> Literal["continue", "end"]:
    """
    Stop workflow execution when an error occurs
    or the maximum step count is reached.
    """

    if state.get("error"):
        return "end"

    if state.get("steps", 0) >= MAX_AGENT_STEPS:
        return "end"

    return "continue"


# ============================================================
# 2. VALIDATE USER QUERY
# ============================================================

def validate_query(state: AgentState) -> dict:
    """Validate the incoming maintenance request."""

    query = state.get("user_query", "")

    current_steps = state.get("steps", 0)

    if current_steps >= MAX_AGENT_STEPS:
        return check_step_limit(state)

    if not isinstance(query, str) or not query.strip():
        return {
            "error": "Please provide a valid maintenance question.",
            "intent": "invalid",
            "steps": current_steps + 1,
        }

    return {
        "error": None,
        "steps": current_steps + 1,
    }


# ============================================================
# 3. EXTRACT MACHINE ID
# ============================================================

def extract_machine_id(state: AgentState) -> dict:
    """Extract machine or tool ID from the query if not supplied."""

    current_steps = state.get("steps", 0)

    if current_steps >= MAX_AGENT_STEPS:
        return check_step_limit(state)

    query = state.get("user_query", "")
    existing_id = state.get("machine_id")

    result = {
        "steps": current_steps + 1,
    }

    if existing_id is not None:
        return result

    patterns = [
        r"\bmachine\s*(?:id)?\s*[:#-]?\s*(\d+)\b",
        r"\btool\s*(?:id)?\s*[:#-]?\s*(\d+)\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)

        if match:
            result["machine_id"] = match.group(1)
            break

    return result


# ============================================================
# 4. DETECT USER INTENT
# ============================================================

def detect_intent(state: AgentState) -> dict:
    """Identify the user's maintenance query intent."""

    current_steps = state.get("steps", 0)

    if current_steps >= MAX_AGENT_STEPS:
        return check_step_limit(state)

    query = state.get("user_query", "").lower()

    action_keywords = [
        "shutdown",
        "shut down",
        "stop machine",
        "stop the machine",
        "restart machine",
        "restart the machine",
        "close incident",
        "stop production",
        "emergency stop",
    ]

    analysis_keywords = [
        "analyze",
        "analyse",
        "analysis",
        "machining data",
        "tool id",
        "tool condition",
        "abnormal",
        "abnormal trends",
        "trend",
        "trends",
        "vibration",
        "overheating",
        "temperature",
        "noise",
        "fault",
        "failure",
        "quality",
        "maintenance",
        "telemetry",
        "sensor",
        "machine health",
        "machine status",
        "spindle",
        "inspection",
        "bearing",
        "coolant",
        "performance",
    ]

    if any(keyword in query for keyword in action_keywords):
        intent = "maintenance_action"

    elif any(keyword in query for keyword in analysis_keywords):
        intent = "maintenance_analysis"

    else:
        intent = "general_query"

    return {
        "intent": intent,
        "steps": current_steps + 1,
    }


# ============================================================
# 5. ANALYZE MAINTENANCE
# ============================================================

def analyze_maintenance(state: AgentState) -> dict:
    """
    Execute the integrated:
    RAG + MySQL Telemetry + Groq maintenance agent.
    """

    current_steps = state.get("steps", 0)

    if current_steps >= MAX_AGENT_STEPS:
        return check_step_limit(state)

    query = state.get("user_query", "")
    machine_id = state.get("machine_id")

    try:

        result = generate_maintenance_response(
            query=query,
            machine_id=machine_id,
        )

        if not isinstance(result, dict):
            return {
                "error": (
                    "Maintenance agent returned an invalid response."
                ),
                "steps": current_steps + 1,
            }

        if result.get("status") != "success":
            return {
                "error": result.get(
                    "message",
                    "Maintenance analysis failed."
                ),
                "steps": current_steps + 1,
            }

        answer = result.get("answer", "")

        if not answer:
            answer = "No maintenance response was generated."

        return {
            "messages": [
                {
                    "role": "assistant",
                    "content": answer,
                }
            ],

            "retrieved_context": {
                "sources": result.get("sources", []),
                "sop_status": result.get("sop_status"),
                "telemetry_status": result.get("telemetry_status"),
            },

            "telemetry_data": result.get("telemetry_data"),

            "steps": current_steps + 1,

            "error": None,
        }

    except Exception as exc:

        return {
            "error": f"Maintenance analysis error: {str(exc)}",
            "steps": current_steps + 1,
        }


# ============================================================
# 6. BUILD LANGGRAPH WORKFLOW
# ============================================================

def build_agent_graph():
    """Build the Manufacturing AI LangGraph workflow."""

    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node(
        "validate_query",
        validate_query
    )

    workflow.add_node(
        "extract_machine_id",
        extract_machine_id
    )

    workflow.add_node(
        "detect_intent",
        detect_intent
    )

    workflow.add_node(
        "analyze_maintenance",
        analyze_maintenance
    )

    # Starting point
    workflow.add_edge(
        START,
        "validate_query"
    )

    # Validation routing
    workflow.add_conditional_edges(
        "validate_query",
        route_after_step,
        {
            "continue": "extract_machine_id",
            "end": END,
        },
    )

    # Machine ID extraction routing
    workflow.add_conditional_edges(
        "extract_machine_id",
        route_after_step,
        {
            "continue": "detect_intent",
            "end": END,
        },
    )

    # Intent detection routing
    workflow.add_conditional_edges(
        "detect_intent",
        route_after_step,
        {
            "continue": "analyze_maintenance",
            "end": END,
        },
    )

    # Maintenance analysis
    workflow.add_edge(
        "analyze_maintenance",
        END
    )

    return workflow.compile()


# ============================================================
# 7. INITIALIZE MANUFACTURING AGENT
# ============================================================

manufacturing_agent = build_agent_graph()


# ============================================================
# 8. RUN MANUFACTURING AGENT
# ============================================================

def run_manufacturing_agent(
    query: str,
    machine_id: Optional[str] = None,
) -> dict:
    """Run the Manufacturing AI Agent."""

    initial_state = {
        "messages": [],
        "user_query": query,
        "machine_id": machine_id,
        "intent": None,
        "retrieved_context": None,
        "telemetry_data": None,
        "recommended_action": None,
        "requires_approval": False,
        "approval_status": None,
        "error": None,
        "steps": 0,
    }

    try:

        result = manufacturing_agent.invoke(
            initial_state,
            config={
                "recursion_limit": max(
                    10,
                    MAX_AGENT_STEPS + 5,
                )
            },
        )

        messages = result.get("messages", [])

        answer = None

        if messages:
            last_message = messages[-1]

            if isinstance(last_message, dict):
                answer = last_message.get("content")

            else:
                answer = getattr(
                    last_message,
                    "content",
                    str(last_message)
                )

        retrieved_context = result.get("retrieved_context") or {}

        return {
            "status": (
                "error"
                if result.get("error")
                else "success"
            ),

            "machine_id": result.get("machine_id"),

            "query": result.get("user_query"),

            "intent": result.get("intent"),

            "steps": result.get("steps"),

            "answer": answer,

            "sources": retrieved_context,

            "telemetry_data": result.get("telemetry_data"),

            "error": result.get("error"),
        }

    except Exception as exc:

        return {
            "status": "error",
            "machine_id": machine_id,
            "query": query,
            "intent": None,
            "steps": 0,
            "answer": None,
            "sources": None,
            "telemetry_data": None,
            "error": str(exc),
        }
