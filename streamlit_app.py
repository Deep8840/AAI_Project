#!/usr/bin/env python3
"""
Streamlit Frontend for Multi-Agent Legal Research System
Provides interactive GUI for MCP + LangGraph + CrewAI integration
"""

import streamlit as st
import requests
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# Configure Streamlit page
st.set_page_config(
    page_title="Legal Research AI Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend API configuration
API_BASE_URL = "http://localhost:8000"

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .status-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .status-success {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .status-error {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
    .status-warning {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
    }
    .agent-box {
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        background-color: #f8f9fa;
    }
    .agent-active {
        border-color: #007bff;
        background-color: #e7f3ff;
    }
    .agent-completed {
        border-color: #28a745;
        background-color: #d4edda;
    }
    .workflow-step {
        display: flex;
        align-items: center;
        margin: 10px 0;
        padding: 10px;
        border-radius: 5px;
        background-color: #f1f3f4;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions
def check_backend_status():
    """Check if backend API is available"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def get_system_status():
    """Get system status from backend"""
    try:
        response = requests.get(f"{API_BASE_URL}/status", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

def send_query(query: str):
    """Send query to backend API"""
    try:
        payload = {
            "query": query,
            "include_research": True,
            "include_synthesis": True,
            "include_analysis": True,
            "include_writing": True,
            "include_editing": True
        }
        response = requests.post(
            f"{API_BASE_URL}/query",
            json=payload,
            timeout=300  # 5 minutes timeout
        )
        return response.json()
    except Exception as e:
        return {"success": False, "error": str(e)}

def get_execution_history():
    """Get execution history from backend"""
    try:
        response = requests.get(f"{API_BASE_URL}/history", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">⚖️ Legal Research AI Assistant</h1>', unsafe_allow_html=True)
    st.markdown("**MCP + LangGraph + CrewAI Integration for Comprehensive Legal Research**")
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 System Control")
        
        # Backend status check
        backend_online = check_backend_status()
        if backend_online:
            st.markdown('<div class="status-box status-success">✅ Backend API: Online</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-box status-error">❌ Backend API: Offline</div>', unsafe_allow_html=True)
            st.error("Please start the backend API server:\n```bash\npython backend_api.py\n```")
            return
        
        # System status
        system_status = get_system_status()
        if system_status:
            if system_status["agent_system_ready"]:
                st.markdown('<div class="status-box status-success">✅ Multi-Agent System: Ready</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-box status-error">❌ Multi-Agent System: Not Ready</div>', unsafe_allow_html=True)
            
            # Current execution status
            if system_status.get("current_execution"):
                st.markdown('<div class="status-box status-warning">🔄 Execution in Progress</div>', unsafe_allow_html=True)
            
            st.metric("Total Executions", system_status.get("execution_count", 0))
        
        # Reset button
        if st.button("🔄 Reset System"):
            with st.spinner("Resetting system..."):
                try:
                    response = requests.post(f"{API_BASE_URL}/reset")
                    if response.status_code == 200:
                        st.success("System reset successfully!")
                        st.experimental_rerun()
                    else:
                        st.error("Failed to reset system")
                except Exception as e:
                    st.error(f"Error: {e}")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Legal Research Query")
        
        # Query input
        query = st.text_area(
            "Enter your legal research question:",
            placeholder="e.g., What are the legal requirements for patent applications in India?",
            height=100
        )
        
        # Example queries
        st.subheader("💡 Example Queries")
        example_queries = [
            "What are the legal requirements for patent applications in India?",
            "What are the compliance requirements for trademark registration in the US?",
            "What are the legal procedures for copyright protection in the EU?",
            "What are the requirements for trade secret protection in California?"
        ]
        
        selected_example = st.selectbox("Choose an example query:", [""] + example_queries)
        if selected_example:
            query = selected_example
            st.text_area("Selected query:", value=query, height=100, disabled=True)
        
        # Submit button
        if st.button("🚀 Start Research", type="primary", disabled=not query.strip()):
            if query.strip():
                process_query(query.strip())
    
    with col2:
        st.header("📊 System Overview")
        
        # Component status
        if st.button("🧪 Test Components"):
            test_components()
        
        # Execution history
        st.subheader("📈 Recent Executions")
        history = get_execution_history()
        if history and history.get("executions"):
            for exec_data in history["executions"][-3:]:  # Show last 3
                status_icon = "✅" if exec_data.get("status") == "completed" else "❌"
                exec_time = exec_data.get("execution_time", 0)
                st.write(f"{status_icon} {exec_data.get('query', 'Unknown')[:50]}... ({exec_time:.1f}s)")
        else:
            st.write("No executions yet")

def process_query(query: str):
    """Process the query and display results with real-time updates"""
    st.header("🔄 Processing Query")
    st.write(f"**Query:** {query}")
    
    # Create containers for dynamic updates
    progress_container = st.container()
    workflow_container = st.container()
    results_container = st.container()
    
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
    
    with workflow_container:
        st.subheader("🤖 Multi-Agent Workflow")
        
        # Agent workflow visualization with status
        agents = [
            ("🔍 Research Specialist", "Gathering information using MCP, RAG, and web search", "research"),
            ("📋 Information Synthesizer", "Organizing and structuring research data", "synthesis"),
            ("🔧 JSON Data Converter", "Converting to structured format", "analysis"),
            ("✍️ Legal Article Writer", "Creating comprehensive article", "writing"),
            ("📝 Final Article Editor", "Polishing and finalizing content", "editing")
        ]
        
        # Create workflow visualization
        workflow_cols = st.columns(len(agents))
        agent_status = {}
        
        for i, (name, desc, key) in enumerate(agents):
            with workflow_cols[i]:
                agent_status[key] = st.empty()
                agent_status[key].markdown(f"""
                <div class="agent-box">
                    <strong>{name}</strong><br>
                    <small>{desc}</small><br>
                    <span style="color: #666;">⏳ Waiting...</span>
                </div>
                """, unsafe_allow_html=True)
    
    # Send query to backend with progress updates
    status_text.text("🚀 Initializing multi-agent workflow...")
    progress_bar.progress(10)
    
    # Simulate workflow progress (in real implementation, this would come from backend)
    workflow_steps = [
        ("research", "🔍 Researching legal requirements..."),
        ("synthesis", "📋 Synthesizing information..."),
        ("analysis", "🔧 Converting to structured format..."),
        ("writing", "✍️ Writing comprehensive article..."),
        ("editing", "📝 Final editing and polishing...")
    ]
    
    # Update agent status as we progress
    for i, (step_key, step_desc) in enumerate(workflow_steps):
        status_text.text(step_desc)
        progress_bar.progress(20 + (i * 15))
        
        # Update agent status to active
        if step_key in agent_status:
            agent_name = next(agent[0] for agent in agents if agent[2] == step_key)
            agent_desc = next(agent[1] for agent in agents if agent[2] == step_key)
            agent_status[step_key].markdown(f"""
            <div class="agent-box agent-active">
                <strong>{agent_name}</strong><br>
                <small>{agent_desc}</small><br>
                <span style="color: #007bff;">🔄 Processing...</span>
            </div>
            """, unsafe_allow_html=True)
        
        time.sleep(0.5)  # Brief pause for visual effect
    
    # Execute the actual query
    with st.spinner("Executing multi-agent workflow..."):
        result = send_query(query)
    
    progress_bar.progress(100)
    status_text.text("✅ Workflow completed!")
    
    # Update all agents to completed status
    for step_key in agent_status:
        agent_name = next(agent[0] for agent in agents if agent[2] == step_key)
        agent_desc = next(agent[1] for agent in agents if agent[2] == step_key)
        status_icon = "✅" if result.get("success") else "❌"
        status_text_agent = "Completed" if result.get("success") else "Failed"
        status_class = "agent-completed" if result.get("success") else "status-error"
        
        agent_status[step_key].markdown(f"""
        <div class="agent-box {status_class}">
            <strong>{agent_name}</strong><br>
            <small>{agent_desc}</small><br>
            <span style="color: {'#28a745' if result.get('success') else '#dc3545'};">{status_icon} {status_text_agent}</span>
        </div>
        """, unsafe_allow_html=True)
    
    # Display results
    with results_container:
        if result.get("success"):
            st.success("✅ Query processed successfully!")
            display_results(result)
        else:
            st.error(f"❌ Query processing failed: {result.get('error', 'Unknown error')}")
            
            # Show error details if available
            if result.get("results"):
                with st.expander("🔍 Error Details"):
                    st.json(result["results"])

def display_results(result: Dict[str, Any]):
    """Display the results from the multi-agent system"""
    st.header("📋 Research Results")
    
    # Execution summary
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Execution Time", f"{result.get('execution_time', 0):.2f}s")
    with col2:
        st.metric("Status", "✅ Success" if result.get('success') else "❌ Failed")
    with col3:
        st.metric("Workflow Steps", result.get('steps', 0))
    
    # Results data
    results_data = result.get('results', {})
    
    # Workflow stages
    st.subheader("🔄 Workflow Stages")
    stages = [
        ("Research", "raw_research_notes"),
        ("Synthesis", "synthesized_notes"),
        ("Analysis", "structured_data"),
        ("Writing", "draft_article"),
        ("Final Report", "final_report")
    ]
    
    tabs = st.tabs([f"{stage[0]}" for stage in stages])
    
    for i, (stage_name, key) in enumerate(stages):
        with tabs[i]:
            content = results_data.get(key, "No content available")
            if content:
                st.text_area(
                    f"{stage_name} Output",
                    value=content,
                    height=300,
                    disabled=True
                )
                st.write(f"**Length:** {len(content)} characters")
            else:
                st.warning(f"No {stage_name.lower()} content available")
    
    # Final article display
    if results_data.get("final_report"):
        st.header("📄 Final Article")
        st.markdown("---")
        
        # Display the final article with proper formatting
        final_article = results_data["final_report"]
        
        # Try to parse and format the article
        if "Legal Requirements for" in final_article:
            st.markdown(final_article)
        else:
            st.text_area("Final Article", value=final_article, height=400, disabled=True)
        
        # Download button
        st.download_button(
            label="📥 Download Article",
            data=final_article,
            file_name=f"legal_research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )

def test_components():
    """Test system components"""
    with st.spinner("Testing system components..."):
        try:
            response = requests.get(f"{API_BASE_URL}/test/components", timeout=10)
            if response.status_code == 200:
                data = response.json()
                st.success("✅ All components are working!")
                
                # Display component status
                components = data.get("components", {})
                
                st.write("**Tools:**")
                for tool, status in components.items():
                    if tool != "agents":
                        st.write(f"- {tool}: {status}")
                
                st.write("**Agents:**")
                agents = components.get("agents", {})
                for agent, status in agents.items():
                    st.write(f"- {agent}: {status}")
                
            else:
                st.error("❌ Component test failed")
        except Exception as e:
            st.error(f"❌ Error testing components: {e}")

if __name__ == "__main__":
    main()