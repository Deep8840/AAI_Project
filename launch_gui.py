#!/usr/bin/env python3
"""
Complete launcher for Legal Research Multi-Agent GUI System
Checks dependencies, starts servers, and provides helpful information
"""

import subprocess
import sys
import time
import os
import webbrowser
import threading
from pathlib import Path

def print_banner():
    """Print startup banner"""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║    ⚖️  Legal Research Multi-Agent GUI System                ║
║                                                              ║
║    🤖 MCP + LangGraph + CrewAI Integration                   ║
║    🎨 Streamlit Frontend + FastAPI Backend                   ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)

def check_python_version():
    """Check Python version"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required. Current version:", sys.version)
        return False
    print(f"✅ Python version: {sys.version.split()[0]}")
    return True

def check_dependencies():
    """Check if required dependencies are installed"""
    print("\n🔍 Checking dependencies...")
    
    required_packages = {
        "fastapi": "FastAPI web framework",
        "uvicorn": "ASGI server",
        "streamlit": "Frontend framework",
        "requests": "HTTP client",
        "plotly": "Data visualization",
        "pandas": "Data processing",
        "crewai": "Multi-agent framework",
        "langgraph": "Workflow orchestration",
        "mcp": "Model Context Protocol"
    }
    
    missing_packages = []
    for package, description in required_packages.items():
        try:
            __import__(package)
            print(f"   ✅ {package}: {description}")
        except ImportError:
            print(f"   ❌ {package}: {description} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("\n📦 Install missing packages with:")
        print(f"   pip install {' '.join(missing_packages)}")
        print("\n   Or install all GUI requirements:")
        print("   pip install -r requirements_gui.txt")
        return False
    
    print("✅ All dependencies found!")
    return True

def check_files():
    """Check if required files exist"""
    print("\n🔍 Checking required files...")
    
    required_files = {
        "multi_agent_system.py": "Core multi-agent system",
        "backend_api.py": "FastAPI backend server",
        "streamlit_app.py": "Streamlit frontend app",
        "rag_mcp_server.py": "MCP server for RAG",
    }
    
    missing_files = []
    for file, description in required_files.items():
        if Path(file).exists():
            print(f"   ✅ {file}: {description}")
        else:
            print(f"   ❌ {file}: {description} - MISSING")
            missing_files.append(file)
    
    if missing_files:
        print(f"\n❌ Missing files: {', '.join(missing_files)}")
        return False
    
    print("✅ All required files found!")
    return True

def check_ollama():
    """Check if Ollama is running"""
    print("\n🔍 Checking Ollama server...")
    try:
        import requests
        response = requests.get("http://localhost:11434", timeout=3)
        print("   ✅ Ollama server: Running")
        return True
    except:
        print("   ⚠️  Ollama server: Not running")
        print("   💡 Start Ollama with: ollama serve")
        print("   💡 Make sure phi3:mini model is available: ollama pull phi3:mini")
        return False

def check_ports():
    """Check if required ports are available"""
    print("\n🔍 Checking port availability...")
    
    import socket
    
    ports = {
        8000: "FastAPI Backend",
        8501: "Streamlit Frontend"
    }
    
    ports_available = True
    for port, service in ports.items():
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        result = sock.connect_ex(('localhost', port))
        sock.close()
        
        if result == 0:
            print(f"   ⚠️  Port {port}: In use ({service})")
            # Note: Ports being in use is not necessarily a failure for this system
            # as we might be restarting services
        else:
            print(f"   ✅ Port {port}: Available ({service})")
    
    return True  # Always return True since port conflicts can be handled

def start_backend():
    """Start the FastAPI backend"""
    print("🚀 Starting FastAPI backend...")
    try:
        # Start backend server
        process = subprocess.Popen([
            sys.executable, "backend_api.py"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        # Wait a moment to see if it starts successfully
        time.sleep(3)
        
        if process.poll() is None:
            print("   ✅ Backend server started successfully")
            return process
        else:
            stdout, stderr = process.communicate()
            print(f"   ❌ Backend failed to start")
            print(f"   Error: {stderr.decode()}")
            return None
            
    except Exception as e:
        print(f"   ❌ Failed to start backend: {e}")
        return None

def start_frontend():
    """Start the Streamlit frontend"""
    print("🎨 Starting Streamlit frontend...")
    try:
        # Start frontend
        process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0",
            "--server.headless", "true"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        # Wait a moment to see if it starts successfully
        time.sleep(5)
        
        if process.poll() is None:
            print("   ✅ Frontend server started successfully")
            return process
        else:
            stdout, stderr = process.communicate()
            print(f"   ❌ Frontend failed to start")
            print(f"   Error: {stderr.decode()}")
            return None
            
    except Exception as e:
        print(f"   ❌ Failed to start frontend: {e}")
        return None

def open_browser():
    """Open browser to the frontend"""
    print("\n🌐 Opening browser...")
    try:
        webbrowser.open("http://localhost:8501")
        print("   ✅ Browser opened to http://localhost:8501")
    except Exception as e:
        print(f"   ⚠️  Could not open browser: {e}")
        print("   💡 Manually open: http://localhost:8501")

def main():
    """Main launcher function"""
    print_banner()
    
    # Pre-flight checks
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Required Files", check_files),
        ("Ollama Server", check_ollama),
        ("Port Availability", check_ports)
    ]
    
    print("🔧 PRE-FLIGHT CHECKS")
    print("=" * 50)
    
    all_checks_passed = True
    for check_name, check_func in checks:
        try:
            if not check_func():
                all_checks_passed = False
        except Exception as e:
            print(f"❌ {check_name} check failed: {e}")
            all_checks_passed = False
    
    if not all_checks_passed:
        print("\n❌ Pre-flight checks failed!")
        print("Please resolve the issues above before starting the system.")
        return
    
    print("\n✅ All pre-flight checks passed!")
    
    # Start servers
    print("\n🚀 STARTING SERVERS")
    print("=" * 50)
    
    # Start backend
    backend_process = start_backend()
    if not backend_process:
        print("❌ Failed to start backend server")
        return
    
    # Wait for backend to be ready
    print("⏳ Waiting for backend to be ready...")
    time.sleep(5)
    
    # Start frontend
    frontend_process = start_frontend()
    if not frontend_process:
        print("❌ Failed to start frontend server")
        backend_process.terminate()
        return
    
    # Wait for frontend to be ready
    print("⏳ Waiting for frontend to be ready...")
    time.sleep(5)
    
    # Success message
    print("\n🎉 SYSTEM READY!")
    print("=" * 50)
    print("📡 Backend API: http://localhost:8000")
    print("🎨 Frontend GUI: http://localhost:8501")
    print("📚 API Docs: http://localhost:8000/docs")
    print("\n💡 Example queries to try:")
    print("   • What are the legal requirements for patent applications in India?")
    print("   • What are the compliance requirements for trademark registration?")
    print("   • What are the legal procedures for copyright protection?")
    
    # Open browser
    open_browser()
    
    print("\n⚠️  Press Ctrl+C to stop both servers")
    print("=" * 50)
    
    try:
        # Keep running until interrupted
        while True:
            time.sleep(1)
            
            # Check if processes are still running
            if backend_process.poll() is not None:
                print("\n❌ Backend process stopped unexpectedly")
                break
            if frontend_process.poll() is not None:
                print("\n❌ Frontend process stopped unexpectedly")
                break
                
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down servers...")
        
        # Terminate processes
        if backend_process:
            backend_process.terminate()
            print("   ✅ Backend server stopped")
        
        if frontend_process:
            frontend_process.terminate()
            print("   ✅ Frontend server stopped")
        
        print("✅ Goodbye!")

if __name__ == "__main__":
    main()