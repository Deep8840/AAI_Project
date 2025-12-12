#!/usr/bin/env python3
"""
RAG MCP Server with Dual Search Integration
Provides Model Context Protocol interface for:
1. Local RAG queries using LlamaIndex
2. Parallel web search using Tavily + Serper
3. Individual search tool access
"""

import asyncio
import json
import os
import warnings
from typing import Any, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor

# MCP and FastMCP imports
from fastmcp import FastMCP
from pydantic import BaseModel

# LlamaIndex imports
from llama_index.core import VectorStoreIndex, StorageContext, Settings, SimpleDirectoryReader
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
import chromadb

# Search tools imports
from tavily import TavilyClient
from crewai_tools import SerperDevTool

warnings.filterwarnings("ignore")

# Initialize MCP server
mcp = FastMCP("RAG-Dual-Search-Server")

# Global variables for lazy loading
query_engine = None
tavily_client = None
serper_tool = None

class SearchQuery(BaseModel):
    query: str
    max_results: Optional[int] = 3

class RAGQuery(BaseModel):
    query: str
    similarity_top_k: Optional[int] = 12

def _initialize_rag_pipeline():
    """Initialize the RAG pipeline with LlamaIndex and ChromaDB"""
    global query_engine
    if query_engine is None:
        print("🧠 Initializing RAG Pipeline...")
        
        # Configure LlamaIndex
        Settings.llm = Ollama(model="llama3", base_url="http://localhost:11434")
        Settings.embed_model = OllamaEmbedding(
            model_name="nomic-embed-text", base_url="http://localhost:11434"
        )
        
        # Load documents
        documents = SimpleDirectoryReader("./legal_docs").load_data()
        node_parser = MarkdownNodeParser()
        nodes = node_parser.get_nodes_from_documents(documents)
        
        # Setup ChromaDB
        db = chromadb.Client()  # In-memory for MCP server
        chroma_collection = db.get_or_create_collection("legal_docs_collection_v2")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Build index
        index = VectorStoreIndex(nodes=nodes, storage_context=storage_context)
        retriever = index.as_retriever(similarity_top_k=12)
        auto_merging_retriever = AutoMergingRetriever(
            retriever, storage_context, verbose=False
        )
        query_engine = RetrieverQueryEngine.from_args(auto_merging_retriever)
        print("✅ RAG Pipeline initialized")

def _initialize_search_tools():
    """Initialize search tools"""
    global tavily_client, serper_tool
    
    if tavily_client is None:
        tavily_api_key = os.getenv("TAVILY_API_KEY")
        if tavily_api_key:
            tavily_client = TavilyClient(api_key=tavily_api_key)
            print("✅ Tavily client initialized")
        else:
            print("⚠️ TAVILY_API_KEY not found")
    
    if serper_tool is None:
        serper_api_key = os.getenv("SERPER_API_KEY")
        if serper_api_key:
            serper_tool = SerperDevTool(max_results=3)
            print("✅ Serper tool initialized")
        else:
            print("⚠️ SERPER_API_KEY not found")

@mcp.tool()
def query_legal_documents(query: str) -> str:
    """
    Query the local legal documents using RAG (Retrieval Augmented Generation).
    Use this for questions about The Patents Act, 1970 and other legal documents.
    
    Args:
        query: The question to ask about the legal documents
        
    Returns:
        Answer based on the legal documents
    """
    _initialize_rag_pipeline()
    
    if query_engine is None:
        return "Error: RAG pipeline not initialized"
    
    try:
        response = query_engine.query(query)
        return str(response)
    except Exception as e:
        return f"Error querying documents: {str(e)}"

@mcp.tool()
def search_tavily(query: str, max_results: int = 3) -> str:
    """
    Search the web using Tavily for comprehensive results.
    
    Args:
        query: Search query
        max_results: Maximum number of results to return
        
    Returns:
        Search results from Tavily
    """
    _initialize_search_tools()
    
    if tavily_client is None:
        return "Error: Tavily client not initialized. Check TAVILY_API_KEY."
    
    try:
        response = tavily_client.search(
            query=query, 
            search_depth="advanced", 
            max_results=max_results
        )
        
        results = []
        for res in response.get('results', []):
            results.append(f"Title: {res.get('title', 'No title')}\n"
                         f"Content: {res.get('content', 'No content')}\n"
                         f"URL: {res.get('url', 'No URL')}\n")
        
        return "\n---\n".join(results)
    except Exception as e:
        return f"Error searching Tavily: {str(e)}"

@mcp.tool()
def search_serper(query: str) -> str:
    """
    Search the web using Google Serper API.
    
    Args:
        query: Search query
        
    Returns:
        Search results from Google via Serper
    """
    _initialize_search_tools()
    
    if serper_tool is None:
        return "Error: Serper tool not initialized. Check SERPER_API_KEY."
    
    try:
        results = serper_tool._run(search_query=query)
        return results
    except Exception as e:
        return f"Error searching Serper: {str(e)}"

@mcp.tool()
def parallel_web_search(query: str, max_results: int = 3) -> str:
    """
    Perform parallel web search using both Tavily and Serper simultaneously.
    This provides comprehensive results from multiple search engines.
    
    Args:
        query: Search query
        max_results: Maximum results per search engine
        
    Returns:
        Combined results from both search engines
    """
    _initialize_search_tools()
    
    def search_tavily_async(q):
        if tavily_client:
            try:
                response = tavily_client.search(
                    query=q, search_depth="advanced", max_results=max_results
                )
                return "\n".join([
                    f"- Title: {res.get('title', 'No title')}\n"
                    f"  Content: {res.get('content', 'No content')}\n"
                    f"  URL: {res.get('url', 'No URL')}"
                    for res in response.get('results', [])
                ])
            except Exception as e:
                return f"Tavily error: {str(e)}"
        return "Tavily not available"
    
    def search_serper_async(q):
        if serper_tool:
            try:
                return serper_tool._run(search_query=q)
            except Exception as e:
                return f"Serper error: {str(e)}"
        return "Serper not available"
    
    # Run both searches in parallel
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_tavily = executor.submit(search_tavily_async, query)
        future_serper = executor.submit(search_serper_async, query)
        
        tavily_results = future_tavily.result()
        serper_results = future_serper.result()
    
    combined_results = (
        "=== TAVILY SEARCH RESULTS ===\n"
        f"{tavily_results}\n\n"
        "=== GOOGLE SERPER RESULTS ===\n"
        f"{serper_results}"
    )
    
    # Limit output size
    if len(combined_results) > 2000:
        combined_results = combined_results[:2000] + "\n... [Results truncated] ..."
    
    return combined_results

@mcp.tool()
def get_server_status() -> str:
    """
    Get the status of all available tools and services.
    
    Returns:
        Status information for RAG pipeline and search tools
    """
    status = {
        "rag_pipeline": "✅ Ready" if query_engine else "❌ Not initialized",
        "tavily_search": "✅ Ready" if tavily_client else "❌ Not available",
        "serper_search": "✅ Ready" if serper_tool else "❌ Not available",
        "available_tools": [
            "query_legal_documents",
            "search_tavily", 
            "search_serper",
            "parallel_web_search",
            "get_server_status"
        ]
    }
    
    return json.dumps(status, indent=2)

if __name__ == "__main__":
    print("🚀 Starting RAG MCP Server with Dual Search...")
    print("Available tools:")
    print("  📚 query_legal_documents - Query local legal documents")
    print("  🔍 search_tavily - Search web using Tavily")
    print("  🔍 search_serper - Search web using Google Serper")
    print("  ⚡ parallel_web_search - Search both engines simultaneously")
    print("  📊 get_server_status - Check server status")
    
    # Initialize tools on startup
    _initialize_search_tools()
    
    # Run the MCP server
    mcp.run()