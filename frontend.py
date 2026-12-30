
import streamlit as st
import requests
import pandas as pd

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Manufacturing AI Assistant",
    page_icon="🏭",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

# ---------------------------------
# HEADER
# ---------------------------------

st.title("🏭 Manufacturing Maintenance Assistant")

st.markdown(
    """
    AI-powered maintenance analysis using
    **MySQL experimental machining data, FAISS RAG and Groq AI**.
    """
)

st.divider()

# ---------------------------------
# API CONNECTION STATUS
# ---------------------------------

st.subheader("Backend Connection")

try:
    health_response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    if health_response.status_code == 200:
        st.success("Backend API is connected.")
    else:
        st.error("Backend API returned an unexpected response.")

except requests.exceptions.RequestException:
    st.error(
        "Cannot connect to FastAPI. "
        "Please start your backend server first."
    )

st.divider()

# ---------------------------------
# USER INPUT
# ---------------------------------

st.subheader("Maintenance Analysis")

with st.form("maintenance_form"):

    tool_id = st.number_input(
        "Tool ID (optional)",
        min_value=1,
        value=81,
        step=1,
        help=(
            "This currently filters the experimental "
            "database using Tool_ID, not a verified physical Machine ID."
        )
    )

    query = st.text_area(
        "Enter your maintenance question",
        value=(
            "Analyze the available machining data. "
            "Identify trends, explain possible causes using "
            "maintenance SOPs, and recommend priority inspections. "
            "Clearly distinguish measured facts from possible causes."
        ),
        height=130,
        max_chars=2000
    )

    submitted = st.form_submit_button(
        "🔍 Analyze Machining Data",
        use_container_width=True
    )

# ---------------------------------
# API REQUEST
# ---------------------------------

if submitted:

    if len(query.strip()) < 3:
        st.warning("Please enter at least 3 characters.")
    else:

        payload = {
            "tool_id": int(tool_id),
            "query": query.strip()
        }

        with st.spinner(
            "Analyzing machining data and retrieving maintenance SOPs..."
        ):

            try:
                response = requests.post(
                    f"{API_URL}/api/maintenance/ask",
                    json=payload,
                    timeout=180
                )

                if response.status_code == 200:

                    result = response.json()

                    st.session_state["maintenance_result"] = result

                elif response.status_code == 422:
                    st.error(
                        "Input validation failed: "
                        + response.text
                    )

                else:
                    st.error(
                        f"API Error {response.status_code}: "
                        f"{response.text}"
                    )

            except requests.exceptions.Timeout:
                st.error(
                    "The analysis took too long. "
                    "Please try again."
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to the backend API. "
                    "Check whether FastAPI is running."
                )

            except requests.exceptions.RequestException as error:
                st.error(f"Request failed: {error}")

# ---------------------------------
# DISPLAY RESULTS
# ---------------------------------

if "maintenance_result" in st.session_state:

    result = st.session_state["maintenance_result"]

    st.divider()
    st.header("📊 Maintenance Analysis Results")

    # Status information

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Agent Status",
        result.get("status", "Unknown")
    )

    col2.metric(
        "SOP Retrieval",
        result.get("sop_status", "Unknown")
    )

    col3.metric(
        "Data Retrieval",
        result.get("telemetry_status", "Unknown")
    )

    # AI answer

    st.subheader("🤖 AI Maintenance Report")

    if result.get("answer"):
        st.markdown(result["answer"])
    else:
        st.warning(
            result.get("message", "No analysis was returned.")
        )

    # SOP documents

    st.subheader("📚 Retrieved SOP Documents")

    sources = result.get("sources", [])

    if sources:
        for source in sources:
            st.write(f"📄 {source}")
    else:
        st.info("No SOP source documents returned.")

    # Experimental machining data

    st.subheader("⚙️ Experimental Machining Data")

    telemetry = result.get("telemetry_data")

    if telemetry:

        st.write(
            "**Data source:**",
            telemetry.get("data_source", "Not available")
        )

        st.write(
            "**Data type:**",
            telemetry.get("data_type", "Not available")
        )

        st.write(
            "**Filter mapping:**",
            telemetry.get("filter_mapping", "Not available")
        )

        records = telemetry.get("records", [])

        st.metric(
            "Records Retrieved",
            telemetry.get(
                "total_records_returned",
                len(records)
            )
        )

        if records:
            df = pd.DataFrame(records)

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning(
                "No experimental machining records were found "
                "for the selected Tool ID."
            )

    else:
        st.info("Experimental machining data was not retrieved.")

    # Safety reminder

    st.divider()

    st.info(
        "Safety reminder: AI recommendations are advisory. "
        "Only authorized maintenance personnel should perform "
        "inspections or corrective actions. Machine shutdown "
        "and incident closure require authorized human approval."
    )
