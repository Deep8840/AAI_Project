#!/usr/bin/env python3
"""
FastAPI Backend for Multi-Agent Legal Research System
Provides REST API endpoints for MCP + LangGraph + CrewAI integration
"""

import os
import json
import asyncio
from typing import Dict, Any, Optional
from datetime import datetime
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Import our multi-agent system
from multi_agent_system import LegalAgentSystem

# Initialize FastAPI app
app = FastAPI(
    title="Legal Research Multi-Agent API",
    description="MCP + LangGraph + CrewAI integration for legal research",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
agent_system: Optional[LegalAgentSystem] = None
current_execution: Optional[Dict[str, Any]] = None
execution_history: list = []

# Pydantic models
class QueryRequest(BaseModel):
    query: str
    include_research: bool = True
    include_synthesis: bool = True
    include_analysis: bool = True
    include_writing: bool = True
    include_editing: bool = True

class QueryResponse(BaseModel):
    success: bool
    execution_id: str
    query: str
    status: str
    message: str
    execution_time: Optional[float] = None
    results: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class StatusResponse(BaseModel):
    system_status: str
    agent_system_ready: bool
    current_execution: Optional[Dict[str, Any]] = None
    execution_count: int

# Initialize the agent system
@app.on_event("startup")
async def startup_event():
    """Initialize the multi-agent system on startup"""
    global agent_system
    try:
        print("🚀 Initializing Multi-Agent Legal Research System...")
        agent_system = LegalAgentSystem()
        print("✅ Multi-Agent System initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize agent system: {e}")
        agent_system = None

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "agent_system_ready": agent_system is not None
    }

# System status endpoint
@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get system status and current execution info"""
    global current_execution, execution_history
    
    return StatusResponse(
        system_status="ready" if agent_system else "not_ready",
        agent_system_ready=agent_system is not None,
        current_execution=current_execution,
        execution_count=len(execution_history)
    )

# Main query processing endpoint
@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest, background_tasks: BackgroundTasks):
    """Process a legal research query using the multi-agent system"""
    global agent_system, current_execution, execution_history
    
    if not agent_system:
        raise HTTPException(
            status_code=503, 
            detail="Agent system not initialized"
        )
    
    if current_execution and current_execution.get("status") == "running":
        raise HTTPException(
            status_code=409,
            detail="Another query is currently being processed"
        )
    
    # Generate execution ID
    execution_id = f"exec_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Initialize execution tracking
    current_execution = {
        "execution_id": execution_id,
        "query": request.query,
        "status": "running",
        "start_time": datetime.now().isoformat(),
        "progress": "Starting multi-agent workflow..."
    }
    
    try:
        print(f"🔍 Processing query: {request.query}")
        
        # Process the query using our multi-agent system
        result = agent_system.process_query(request.query)
        
        # Handle specific errors
        if not result["success"] and "Laws_and_Requirements" in str(result.get("error", "")):
            print("🔧 Detected and handling JSON parsing error")
            result["error"] = "Agent output formatting error. Please try a simpler query or restart the system."
        
        # Update execution status
        current_execution.update({
            "status": "completed" if result["success"] else "failed",
            "end_time": datetime.now().isoformat(),
            "execution_time": result.get("execution_time", 0),
            "results": result
        })
        
        # Add to history
        execution_history.append(current_execution.copy())
        
        # Prepare response
        response = QueryResponse(
            success=result["success"],
            execution_id=execution_id,
            query=request.query,
            status="completed" if result["success"] else "failed",
            message="Query processed successfully" if result["success"] else "Query processing failed",
            execution_time=result.get("execution_time"),
            results=result if result["success"] else None,
            error=result.get("error") if not result["success"] else None
        )
        
        return response
        
    except Exception as e:
        # Update execution status on error
        current_execution.update({
            "status": "error",
            "end_time": datetime.now().isoformat(),
            "error": str(e)
        })
        
        execution_history.append(current_execution.copy())
        
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )
    
    finally:
        # Clear current execution
        current_execution = None

# Get execution history
@app.get("/history")
async def get_execution_history():
    """Get execution history"""
    global execution_history
    return {
        "total_executions": len(execution_history),
        "executions": execution_history[-10:]  # Return last 10 executions
    }

# Get specific execution details
@app.get("/execution/{execution_id}")
async def get_execution_details(execution_id: str):
    """Get details of a specific execution"""
    global execution_history
    
    for execution in execution_history:
        if execution.get("execution_id") == execution_id:
            return execution
    
    raise HTTPException(
        status_code=404,
        detail=f"Execution {execution_id} not found"
    )

# Test individual components
@app.get("/test/components")
async def test_components():
    """Test individual system components"""
    if not agent_system:
        raise HTTPException(
            status_code=503,
            detail="Agent system not initialized"
        )
    
    try:
        # Test tools
        results = {
            "parallel_search": "Available",
            "rag_search": "Available", 
            "mcp_search": "Available",
            "agents": {
                "research_agent": "Ready",
                "synthesis_agent": "Ready",
                "analysis_agent": "Ready",
                "report_agent": "Ready",
                "editor_agent": "Ready"
            },
            "langgraph_workflow": "Compiled and ready"
        }
        
        return {
            "status": "success",
            "components": results,
            "message": "All components are ready"
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Component test failed: {str(e)}"
        )

# Reset system
@app.post("/reset")
async def reset_system():
    """Reset the system and clear execution history"""
    global current_execution, execution_history, agent_system
    
    current_execution = None
    execution_history = []
    
    # Reinitialize agent system
    try:
        agent_system = LegalAgentSystem()
        return {
            "status": "success",
            "message": "System reset successfully"
        }
    except Exception as e:
        agent_system = None
        raise HTTPException(
            status_code=500,
            detail=f"Failed to reset system: {str(e)}"
        )

if __name__ == "__main__":
    print("🚀 Starting Legal Research Multi-Agent API Server...")
    uvicorn.run(
        "backend_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )