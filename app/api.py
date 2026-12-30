
import truststore

# Use Windows trusted certificates
truststore.inject_into_ssl()

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import APP_NAME, APP_VERSION
from app.graph import run_manufacturing_agent
from app.services.maintenance_agent import (
    generate_maintenance_response,
)


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="AI-powered Manufacturing Maintenance Assistant"
)


# Request schema
class MaintenanceRequest(BaseModel):

    machine_id: Optional[str] = Field(
        default=None,
        max_length=64
    )

    tool_id: Optional[int] = Field(
        default=None,
        ge=1
    )

    query: str = Field(
        min_length=3,
        max_length=2000
    )


# Health check
@app.get("/health")
def health_check():

    return {
        "status": "success",
        "application": APP_NAME,
        "version": APP_VERSION,
        "message": "Manufacturing AI Agent API is running"
    }


# Combined MySQL + FAISS + Groq maintenance endpoint
@app.post("/api/maintenance/ask")
def ask_maintenance(request: MaintenanceRequest):

    if request.tool_id is not None and request.machine_id is not None:
        raise HTTPException(
            status_code=400,
            detail="Provide either tool_id or machine_id, not both."
        )

    # Do not treat a physical machine ID as a database Tool_ID.
    if request.tool_id is not None:
        result = generate_maintenance_response(
            query=request.query,
            machine_id=request.tool_id
        )

    else:
        result = generate_maintenance_response(
            query=request.query,
            machine_id=None
        )

    if result.get("status") != "success":
        raise HTTPException(
            status_code=500,
            detail=result.get("message", "Maintenance analysis failed.")
        )

    return result


# Existing LangGraph endpoint
@app.post("/api/agent/ask")
def ask_manufacturing_agent(request: MaintenanceRequest):

    result = run_manufacturing_agent(
        query=request.query,
        machine_id=request.machine_id
    )

    return result
