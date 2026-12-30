import json
import math
import statistics
import truststore

# Use Windows trusted certificates for secure Groq connections.
truststore.inject_into_ssl()

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import (
    GROQ_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
)

from app.tools.rag_search import (
    search_maintenance_sops,
    format_search_results,
)

from app.tools.telemetry_query import query_machining_data


# ============================================================
# 0. SELECT THE RELEVANT SOP DOCUMENT
# ============================================================

def select_sop_source(query: str) -> str | None:
    """
    Identify the SOP document relevant to the user's question.

    Returns:
        A specific SOP filename when one topic is identified.
        None when the question is general or covers multiple topics.
    """

    text = query.lower()

    available_sources = (
        "cnc_overheating.txt",
        "cnc_vibration.txt",
        "preventive_maintenance.txt",
    )

    # Explicit filename takes priority.
    for filename in available_sources:
        if filename in text:
            return filename

    overheating_keywords = [
        "overheating",
        "overheat",
        "high temperature",
        "machine temperature",
        "spindle temperature",
        "motor temperature",
        "cooling system warning",
        "cooling system failure",
        "low coolant",
        "blocked ventilation",
        "bearing friction",
    ]

    vibration_keywords = [
        "abnormal vibration",
        "machine vibration",
        "excessive vibration",
        "unusual noise",
        "machine noise",
        "tool imbalance",
        "spindle bearing",
        "mechanical alignment",
    ]

    preventive_keywords = [
        "preventive maintenance",
        "daily inspection",
        "weekly inspection",
        "monthly inspection",
        "inspection schedule",
        "maintenance schedule",
        "routine inspection",
    ]

    matches = []

    if any(keyword in text for keyword in overheating_keywords):
        matches.append("cnc_overheating.txt")

    if any(keyword in text for keyword in vibration_keywords):
        matches.append("cnc_vibration.txt")

    if any(keyword in text for keyword in preventive_keywords):
        matches.append("preventive_maintenance.txt")

    # Restrict retrieval only when one topic is clearly identified.
    if len(matches) == 1:
        return matches[0]

    # General or multi-topic question: search all SOPs.
    return None


# ============================================================
# 0.1 DETECT SOP-ONLY QUESTIONS
# ============================================================

def is_sop_only_request(query: str) -> bool:
    """
    Detect requests that require answers strictly from SOP
    documents, without telemetry analysis or general knowledge.
    """

    text = query.lower()

    sop_only_phrases = [
        "exact recommended precautions",
        "exact precautions",
        "list the precautions",
        "list exact",
        "only use the sop",
        "only use sop",
        "do not use general machining knowledge",
        "do not use general knowledge",
        "do not invent",
        "what does the sop say",
        "what do the sops say",
        "from the sop",
        "in the sop",
        "mention the source document",
    ]

    if any(phrase in text for phrase in sop_only_phrases):
        return True

    # "According to" is SOP-only when the user identifies
    # an SOP document or explicitly mentions an SOP.
    if "according to" in text:
        if "sop" in text or ".txt" in text:
            return True

    return False


# ============================================================
# 1. INITIALIZE GROQ LLM
# ============================================================

def get_llm():
    """Initialize Groq language model."""

    if not GROQ_API_KEY:
        raise ValueError(
            "Groq API key is missing. Check your .env file."
        )

    return ChatGroq(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        api_key=GROQ_API_KEY,
    )


# ============================================================
# 2. CALCULATE MACHINING DATA STATISTICS
# ============================================================

def calculate_machining_statistics(
    telemetry_result: dict,
) -> dict:
    """
    Calculate descriptive statistics from experimental
    machining records.

    No abnormal thresholds are invented.

    First and last values represent returned record order,
    not necessarily chronological measurements.
    """

    records = telemetry_result.get("records", [])

    if not records:
        return {
            "status": "unavailable",
            "message": "No machining records available.",
            "total_records": 0,
            "parameters": {},
        }

    numeric_parameters = [
        "TCond",
        "Machined_length",
        "Init_diameter",
        "Final_diameter",
        "CTime",
        "ap",
        "vc",
        "f",
        "Ra",
        "Rz",
        "Rsk",
        "Rku",
        "RSm",
        "Rt",
    ]

    parameter_statistics = {}

    for parameter in numeric_parameters:

        values = []

        for record in records:

            value = record.get(parameter)

            if value is None:
                continue

            try:
                numeric_value = float(value)

                if math.isfinite(numeric_value):
                    values.append(numeric_value)

            except (ValueError, TypeError):
                continue

        if not values:
            continue

        parameter_statistics[parameter] = {
            "count": len(values),
            "minimum": round(min(values), 4),
            "maximum": round(max(values), 4),
            "average": round(statistics.mean(values), 4),
            "first_returned_value": round(values[0], 4),
            "last_returned_value": round(values[-1], 4),
            "difference_in_returned_order": round(
                values[-1] - values[0],
                4,
            ),
        }

        if len(values) > 1:
            parameter_statistics[parameter]["std_dev"] = round(
                statistics.stdev(values),
                4,
            )
        else:
            parameter_statistics[parameter]["std_dev"] = None

    return {
        "status": "success",
        "total_records": len(records),
        "parameters": parameter_statistics,
        "interpretation_note": (
            "Statistics describe the retrieved experimental "
            "records. First and last values follow database "
            "return order and must not be interpreted as "
            "chronological trends without a validated ordering."
        ),
    }


# ============================================================
# 3. PREPARE TELEMETRY CONTEXT
# ============================================================

def prepare_telemetry_context(
    telemetry_result: dict,
) -> tuple[str, dict]:
    """Prepare machining records and calculated statistics."""

    telemetry_status = telemetry_result.get(
        "status",
        "unknown",
    )

    if telemetry_status != "success":

        message = telemetry_result.get(
            "message",
            "Machining data unavailable.",
        )

        return (
            "Experimental machining data unavailable.\n"
            + str(message),
            {
                "status": telemetry_status,
                "message": message,
            },
        )

    records = telemetry_result.get("records", [])

    if not records:
        return (
            "No experimental machining records were returned.",
            {
                "status": "empty",
                "total_records": 0,
            },
        )

    statistics_result = calculate_machining_statistics(
        telemetry_result
    )

    telemetry_summary = {
        "data_source": telemetry_result.get("data_source"),
        "data_type": telemetry_result.get("data_type"),
        "machine_id_filter": telemetry_result.get(
            "machine_id_filter"
        ),
        "filter_mapping": telemetry_result.get(
            "filter_mapping"
        ),
        "total_records": len(records),
        "statistics": statistics_result,
        "records": records,
    }

    telemetry_context = json.dumps(
        telemetry_summary,
        indent=2,
        default=str,
    )

    return telemetry_context, {
        "status": "success",
        "total_records": len(records),
        "statistics": statistics_result,
        "data_source": telemetry_result.get("data_source"),
        "data_type": telemetry_result.get("data_type"),
        "machine_id_filter": telemetry_result.get(
            "machine_id_filter"
        ),
        "filter_mapping": telemetry_result.get(
            "filter_mapping"
        ),
        "records": records,
    }


# ============================================================
# 4. GENERATE MAINTENANCE RESPONSE
# ============================================================

def generate_maintenance_response(
    query: str,
    machine_id: str = None,
) -> dict:
    """
    Generate an evidence-based maintenance response using:

    1. MySQL experimental machining data.
    2. Python statistical analysis.
    3. FAISS maintenance SOP retrieval.
    4. Groq LLM.

    SOP-only questions skip telemetry retrieval and use
    only the retrieved SOP context.
    """

    if not query or not query.strip():

        return {
            "status": "error",
            "message": "Please provide a maintenance question.",
        }

    try:

        # ----------------------------------------------------
        # STEP 1: IDENTIFY THE REQUEST TYPE
        # ----------------------------------------------------

        selected_sop = select_sop_source(query)

        sop_only = is_sop_only_request(query)

        # ----------------------------------------------------
        # STEP 2: RETRIEVE MYSQL DATA WHEN NEEDED
        # ----------------------------------------------------

        if sop_only:

            # SOP-only questions do not need MySQL data.
            telemetry_result = {
                "status": "skipped",
                "message": (
                    "Telemetry retrieval skipped because "
                    "this is an SOP-only question."
                ),
                "records": [],
            }

        elif machine_id is not None:

            telemetry_result = query_machining_data(
                machine_id=machine_id,
                limit=20,
            )

        else:

            telemetry_result = {
                "status": "skipped",
                "message": (
                    "Machine or tool identifier was not provided."
                ),
                "records": [],
            }

        telemetry_status = telemetry_result.get(
            "status",
            "unknown",
        )

        # ----------------------------------------------------
        # STEP 3: CALCULATE STATISTICS
        # ----------------------------------------------------

        telemetry_context, telemetry_data = (
            prepare_telemetry_context(telemetry_result)
        )

        # ----------------------------------------------------
        # STEP 4: RETRIEVE RELEVANT SOP DOCUMENTS
        # ----------------------------------------------------

        search_result = search_maintenance_sops(
            query=query,
            k=3,
            source=selected_sop,
        )

        if search_result.get("status") != "success":

            return {
                "status": "error",
                "message": (
                    "SOP retrieval failed: "
                    + str(search_result.get("message"))
                ),
                "telemetry_status": telemetry_status,
                "telemetry_data": telemetry_data,
            }

        # ----------------------------------------------------
        # STEP 5: HANDLE EMPTY SOP RESULTS
        # ----------------------------------------------------

        if not search_result.get("results"):

            if selected_sop is not None or sop_only:

                requested_document = (
                    selected_sop or "the available SOP documents"
                )

                return {
                    "status": "success",
                    "query": query,
                    "machine_id": machine_id,
                    "answer": (
                        f"No relevant information was found in "
                        f"{requested_document}. "
                        "No unsupported SOP instructions "
                        "have been generated."
                    ),
                    "sources": [],
                    "sop_status": "no_relevant_content",
                    "telemetry_status": telemetry_status,
                    "telemetry_data": telemetry_data,
                }

        # ----------------------------------------------------
        # STEP 6: FORMAT SOP CONTEXT
        # ----------------------------------------------------

        sop_context = format_search_results(search_result)

        sop_sources = sorted({
            result["source"]
            for result in search_result.get("results", [])
            if result.get("source")
        })

        # ----------------------------------------------------
        # STEP 7: INITIALIZE GROQ
        # ----------------------------------------------------

        llm = get_llm()

        # ----------------------------------------------------
        # STEP 8: PREPARE SYSTEM PROMPT
        # ----------------------------------------------------

        if sop_only:

            system_prompt = """
You are an evidence-grounded CNC Maintenance SOP Assistant.

The user is asking for information from a maintenance SOP.

STRICT DOCUMENT RULES:

1. Use only the supplied FAISS SOP context.
2. Do not use general machining knowledge.
3. Do not invent precautions, maintenance steps or procedures.
4. Do not add recommendations that are not explicitly
   documented in the supplied SOP.
5. Preserve the distinction between:
   - Symptoms
   - Possible Causes
   - Recommended Precautions
   - Maintenance Action
6. Clearly identify the source filename and SOP section.
7. If a requested detail is not present, say:
   "This information is not specified in the supplied SOP."
8. Do not treat possible causes as confirmed machine faults.
9. Do not mix content from other SOP documents.
10. Do not invent section numbers or document references.

SAFETY:

- Do not recommend touching hot machine components.
- Do not recommend unauthorized repairs.
- Do not recommend bypassing approved safety procedures.
- Maintenance work must follow the supplied SOP and
  applicable authorized procedures.

RESPONSE FORMAT:

1. Requested SOP Document
2. Symptoms (if requested)
3. Possible Causes (if requested)
4. Recommended Precautions
5. Maintenance Actions
6. Information Not Specified in the SOP

Use concise, clear bullet points.
"""

        else:

            system_prompt = """
You are an AI-powered Manufacturing Maintenance Assistant.

Analyze experimental machining data and relevant maintenance
SOP documents using evidence-based reasoning.

DATA ACCURACY:

- The MySQL dataset contains experimental machining data.
- It is NOT live CNC sensor telemetry.
- The machine_id filter is temporarily mapped to Tool_ID.
- Do not claim Tool_ID is a verified physical Machine_ID.
- Do not invent engineering thresholds.
- Do not classify values as abnormal without documented
  reference limits.
- Statistical differences do not automatically indicate
  equipment failure.
- First and last returned values are not necessarily
  chronological measurements.
- Clearly report unavailable data.

SOP REQUIREMENTS:

- Use only the supplied SOP context for SOP-based claims.
- Mention the relevant source document.
- Do not invent SOP procedures.
- Label possible causes as possible causes, not confirmed faults.
- Keep measured facts separate from recommendations.

SAFETY:

- Never instruct operators to touch hot components.
- Never recommend unauthorized repairs.
- Never independently execute machine shutdown.
- Machine shutdown, restart and incident closure require
  authorized human approval.
- Recommend qualified maintenance personnel.

RESPONSE FORMAT:

1. Data Availability and Source
2. Observed Machining Measurements
3. Statistical Analysis
4. Potential Quality Concerns
5. Possible Maintenance Causes
6. Recommended Priority Inspections
7. Safety Precautions
8. Relevant SOP Documents
9. Conclusion

Use clear headings, tables and bullet points.
"""

        # ----------------------------------------------------
        # STEP 9: PREPARE USER PROMPT
        # ----------------------------------------------------

        if sop_only:

            user_prompt = f"""
Maintenance Question:
{query}

REQUESTED SOP:
{selected_sop or "Relevant available SOP documents"}

RETRIEVED SOP CONTENT:

{sop_context}

IMPORTANT:

Answer using only the retrieved SOP content.

Do not use MySQL experimental data.
Do not use general machining knowledge.
Do not add procedures or precautions from outside the SOP.

For each instruction:
- State the actual documented instruction.
- Mention its source filename.
- Mention its section where identifiable.

If the information is missing, explicitly say so.

Do not invent section numbers or document references.
"""

        else:

            user_prompt = f"""
Requested Identifier: {machine_id or "Not provided"}

Maintenance Question:
{query}

MYSQL EXPERIMENTAL MACHINING DATA
AND PYTHON STATISTICAL ANALYSIS:

{telemetry_context}

FAISS MAINTENANCE SOP CONTEXT:

{sop_context}

Prepare an evidence-based maintenance analysis.

IMPORTANT:

1. Report actual retrieved machining measurements.
2. Explain calculated statistical summaries.
3. Do not automatically classify variations as faults.
4. Connect possible causes with relevant SOP evidence.
5. Recommend inspections only when supported by the data
   and supplied SOP.
6. Distinguish measured facts, statistical observations,
   possible causes and recommendations.
7. Explain missing data and reference limits.
8. Never describe experimental records as live telemetry.
9. Never assume Tool_ID is a verified physical Machine_ID.
10. Do not invent maintenance procedures.
"""

        # ----------------------------------------------------
        # STEP 10: GENERATE GROQ RESPONSE
        # ----------------------------------------------------

        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

        answer = response.content

        if not isinstance(answer, str):
            answer = str(answer)

        # ----------------------------------------------------
        # STEP 11: RETURN STRUCTURED RESULT
        # ----------------------------------------------------

        return {
            "status": "success",
            "query": query,
            "machine_id": machine_id,
            "answer": answer,
            "sources": sop_sources,
            "sop_status": "success",
            "telemetry_status": telemetry_status,
            "telemetry_data": telemetry_data,
        }

    except Exception as error:

        return {
            "status": "error",
            "message": str(error),
        }