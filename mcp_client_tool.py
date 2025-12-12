#!/usr/bin/env python3
"""
MCP Client Tool for CrewAI Integration
Provides a simple interface to communicate with MCP servers from CrewAI agents
"""

import asyncio
import subprocess
import time
import json
from typing import Optional, Dict, Any
from crewai.tools import BaseTool

# MCP imports with fallback
try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False

class SimpleMCPTool(BaseTool):
    """Simplified MCP tool for easy CrewAI integration"""
    name: str = "MCP Tool"
    description: str = "Access MCP server for RAG and web search capabilities"
    
    # Define fields for Pydantic validation
    server_script: str = "rag_mcp_server.py"
    server_process: Optional[Any] = None
    
    def __init__(self, server_script: str = "rag_mcp_server.py", **kwargs):
        super().__init__(**kwargs)
        self.server_script = server_script
        self.server_process = None
        
    def _run(self, query: str, tool_name: str = "rag_query") -> str:
        """Execute MCP tool call"""
        if not MCP_AVAILABLE:
            return "❌ MCP not available. Install with: pip install mcp"
        
        try:
            # Run async MCP call in sync context
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(self._async_call(query, tool_name))
            finally:
                loop.close()
        except Exception as e:
            return f"❌ MCP call failed: {str(e)}"
    
    async def _async_call(self, query: str, tool_name: str) -> str:
        """Async MCP server communication"""
        try:
            # Setup server parameters
            server_params = StdioServerParameters(
                command="python",
                args=[self.server_script]
            )
            
            # Connect and execute
            async with stdio_client(server_params) as (read, write):
                session = ClientSession(read, write)
                await session.initialize()
                
                # Prepare arguments based on tool
                if tool_name == "rag_query":
                    args = {"query": query}
                elif tool_name == "parallel_search":
                    args = {"query": query, "max_results": 3}
                else:
                    args = {"query": query}
                
                # Call MCP tool
                result = await session.call_tool(tool_name, args)
                
                if result.content:
                    return str(result.content[0].text)
                else:
                    return "No results from MCP server"
                    
        except Exception as e:
            return f"MCP async call error: {str(e)}"

class MCPRAGTool(SimpleMCPTool):
    """MCP tool specifically for RAG queries"""
    name: str = "MCP RAG Search"
    description: str = "Search local documents using MCP RAG server"
    
    def _run(self, query: str) -> str:
        return super()._run(query, "rag_query")

class MCPWebTool(SimpleMCPTool):
    """MCP tool specifically for web search"""
    name: str = "MCP Web Search" 
    description: str = "Search web sources using MCP parallel search"
    
    def _run(self, query: str) -> str:
        return super()._run(query, "parallel_search")

# Test function
def test_mcp_tools():
    """Test MCP tools"""
    print("🧪 Testing MCP Tools")
    print("=" * 40)
    
    if not MCP_AVAILABLE:
        print("❌ MCP not available")
        return False
    
    # Test RAG tool
    print("1️⃣ Testing MCP RAG Tool...")
    rag_tool = MCPRAGTool()
    rag_result = rag_tool._run("What is patent law?")
    print(f"   Result: {rag_result[:100]}...")
    
    # Test Web tool
    print("\n2️⃣ Testing MCP Web Tool...")
    web_tool = MCPWebTool()
    web_result = web_tool._run("patent requirements India")
    print(f"   Result: {web_result[:100]}...")
    
    print("\n✅ MCP Tools test completed")
    return True

if __name__ == "__main__":
    test_mcp_tools()