
from typing import Annotated, Optional, TypedDict, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """
    Shared state between Manufacturing AI Agent nodes.

    Supports:
    - User queries
    - Machine and tool identification
    - Intent detection
    - RAG document retrieval
    - MySQL telemetry
    - AI maintenance recommendations
    - Human approval tracking
    - Error handling
    """

    # --------------------------------------------------------
    # Conversation
    # --------------------------------------------------------

    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]

    user_query: str

    # --------------------------------------------------------
    # Machine and Tool Information
    # --------------------------------------------------------

    machine_id: Optional[str]

    tool_id: Optional[str]

    # --------------------------------------------------------
    # Intent Classification
    # --------------------------------------------------------

    intent: Optional[str]

    # Possible intents:
    # maintenance_analysis
    # maintenance_action
    # general_query
    # invalid

    # --------------------------------------------------------
    # RAG Retrieved Context
    # --------------------------------------------------------

    retrieved_context: Optional[dict[str, Any]]

    # --------------------------------------------------------
    # Machine Telemetry Information
    # --------------------------------------------------------

    telemetry_data: Optional[Any]

    # Telemetry information can contain:
    # temperature
    # vibration
    # spindle_speed
    # feed_rate
    # machine_status
    # tool_condition

    # --------------------------------------------------------
    # Maintenance Recommendation
    # --------------------------------------------------------

    recommended_action: Optional[str]

    # --------------------------------------------------------
    # Human Approval Workflow
    # --------------------------------------------------------

    requires_approval: bool

    approval_status: Optional[str]

    # Possible approval statuses:
    # pending
    # approved
    # rejected
    # not_required

    approved_by: Optional[str]

    approval_reason: Optional[str]

    # --------------------------------------------------------
    # Execution Tracking
    # --------------------------------------------------------

    steps: int

    # --------------------------------------------------------
    # Error Handling
    # --------------------------------------------------------

    error: Optional[str]
