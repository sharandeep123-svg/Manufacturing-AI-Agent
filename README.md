\# Manufacturing AI Agent



An AI-powered Manufacturing Maintenance Assistant that combines experimental machining data, maintenance Standard Operating Procedures (SOPs), and Large Language Models to support maintenance analysis and decision-making.



\## 1. Project Overview



The Manufacturing AI Agent helps users analyze machining data, retrieve relevant maintenance procedures, identify possible abnormal conditions, and generate maintenance recommendations.



The application integrates:



\- \*\*LangGraph\*\* – workflow orchestration.

\- \*\*LangChain\*\* – LLM and retrieval integration.

\- \*\*FAISS\*\* – vector-based SOP retrieval.

\- \*\*Hugging Face\*\* – sentence-transformer embeddings.

\- \*\*MySQL\*\* – experimental machining data retrieval.

\- \*\*Groq\*\* – AI-powered response generation.

\- \*\*FastAPI\*\* – backend REST API.

\- \*\*Streamlit\*\* – interactive frontend.

\- \*\*Pytest\*\* – automated testing.



\## 2. Key Features



\### Maintenance Analysis

\- Accepts natural-language maintenance questions.

\- Analyzes available experimental machining records.

\- Retrieves relevant maintenance SOP documents.

\- Generates AI-assisted maintenance reports.

\- Separates available measured information from possible causes.



\### Retrieval-Augmented Generation (RAG)

\- Uses FAISS for similarity-based document retrieval.

\- Uses sentence-transformer embeddings.

\- Retrieves relevant maintenance knowledge from SOP documents.

\- Grounds maintenance recommendations in retrieved information.



\### Experimental Data Retrieval

\- Connects to MySQL.

\- Retrieves machining records using the configured database filters.

\- Supports filtering through the Tool\_ID mapping used by the current data integration.

\- Displays retrieved records in the frontend.



\*\*Important:\*\* The connected machining dataset contains experimental data. It should not be represented as live CNC sensor telemetry.



\### Safety and Error Handling

\- Validates maintenance requests.

\- Handles database and retrieval failures.

\- Requires human authorization for safety-critical actions.

\- Includes a configurable maximum agent-step limit.



\## 3. Project Architecture



```text

User

&#x20;|

&#x20;v

Streamlit Frontend

&#x20;|

&#x20;v

FastAPI Backend

&#x20;|

&#x20;+----------------------------+

&#x20;|                            |

&#x20;v                            v

Maintenance API          LangGraph API

&#x20;|                            |

&#x20;v                            v

Maintenance Agent         Agent Workflow

&#x20;|                            |

&#x20;+-------------+--------------+

&#x20;              |

&#x20;      +-------+-------+

&#x20;      |               |

&#x20;      v               v

&#x20;  MySQL Data       FAISS RAG

&#x20;      |               |

&#x20;      +-------+-------+

&#x20;              |

&#x20;              v

&#x20;         Groq LLM

&#x20;              |

&#x20;              v

&#x20;     Maintenance Report

&#x20;              |

&#x20;              v

&#x20;      Streamlit Results

```



\## 4. Project Structure



```text

Manufacturing\_AI\_Agent/

|

|-- app/

|   |-- agent.py

|   |-- api.py

|   |-- config.py

|   |-- graph.py

|   |-- state.py

|   |

|   |-- rag/

|   |-- services/

|   |-- tools/

|

|-- data/

|   |-- maintenance\_sop/

|       |-- cnc\_overheating.txt

|       |-- cnc\_vibration.txt

|       |-- preventive\_maintenance.txt

|

|-- vectorstore/

|   |-- index.faiss

|   |-- index.pkl

|

|-- tests/

|   |-- test\_error\_handling.py

|   |-- test\_maintenance\_agent.py

|   |-- test\_step\_limit.py

|

|-- docs/

|

|-- frontend.py

|-- requirements.txt

|-- README.md

|-- .env.example

```



\## 5. Installation and Setup



\### Prerequisites



\- Python 3.11

\- MySQL Server

\- Groq API key

\- Windows CMD or PowerShell



\### Step 1: Clone or open the project



```cmd

cd D:\\Manufacturing\_AI\_Agent

```



\### Step 2: Activate the virtual environment



```cmd

Manufacturing\_AI\_Agent\\Scripts\\activate

```



\### Step 3: Install dependencies



```cmd

python -m pip install -r requirements.txt

```



\### Step 4: Configure environment variables



Create a `.env` file using `.env.example` as a reference.



Configure the required Groq and MySQL credentials.



Do not upload your `.env` file or API keys to GitHub.



\### Step 5: Verify database configuration



Ensure MySQL is running and the configured database and machining-data table are available.



\### Step 6: Verify the FAISS vector store



Ensure these files are available:



```text

vectorstore/index.faiss

vectorstore/index.pkl

```



\## 6. Run the Application



Open two CMD terminals.



\### Terminal 1: Start FastAPI



Activate the virtual environment and run:



```cmd

python -m uvicorn app.api:app --reload

```



Backend address:



```text

http://127.0.0.1:8000

```



API documentation:



```text

http://127.0.0.1:8000/docs

```



Health endpoint:



```text

http://127.0.0.1:8000/health

```



\### Terminal 2: Start Streamlit



Activate the virtual environment and run:



```cmd

streamlit run frontend.py

```



Streamlit will display the local application URL in the terminal.



\## 7. API Endpoints



| Method | Endpoint | Purpose |

|---|---|---|

| GET | `/health` | Check backend availability |

| POST | `/api/maintenance/ask` | Run integrated maintenance analysis |

| POST | `/api/agent/ask` | Run the LangGraph agent workflow |



Interactive API documentation:



```text

http://127.0.0.1:8000/docs

```



\## 8. Maintenance SOP Knowledge Base



The current SOP knowledge base contains:



1\. `cnc\_overheating.txt`

2\. `cnc\_vibration.txt`

3\. `preventive\_maintenance.txt`



These documents provide maintenance knowledge for retrieval and AI-assisted analysis.



\## 9. Automated Testing



The project uses Pytest.



Run all tests:



```cmd

python -m pytest -v

```



Run individual test suites:



```cmd

python -m pytest tests\\test\_error\_handling.py -v

python -m pytest tests\\test\_maintenance\_agent.py -v

python -m pytest tests\\test\_step\_limit.py -v

```



\### Latest Test Results



| Test Suite | Passed |

|---|---:|

| Error handling | 24 |

| Maintenance and safety validation | 20 |

| Step-limit validation | 11 |

| \*\*Total\*\* | \*\*55\*\* |



Latest recorded result:



\*\*55 passed, 0 failed.\*\*



\## 10. Safety Considerations



\- AI-generated recommendations are advisory.

\- Experimental machining records must not be described as live sensor readings.

\- Physical machine shutdown and restart require authorized human approval.

\- Incident closure requires authorized approval.

\- AI-generated recommendations should be reviewed by qualified maintenance personnel before implementation.



\## 11. Current Project Status



| Component | Status |

|---|---|

| RAG grounding validation | Completed |

| Error handling tests | Completed |

| Safety validation tests | Completed |

| Step-limit validation | Completed |

| Final documentation | In progress |

| Final demonstration | Pending |



\## 12. Future Improvements



\- Add more maintenance SOP documents.

\- Improve abnormal-condition detection.

\- Add role-based access and approval workflows.

\- Improve monitoring and logging.

\- Add more integration and end-to-end tests.

\- Extend the dashboard with additional maintenance analytics.



\---



\*\*Project:\*\* Manufacturing AI Agent  

\*\*Version:\*\* 1.0.0  

\*\*Primary purpose:\*\* AI-assisted manufacturing maintenance analysis.



