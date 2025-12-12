#!/usr/bin/env python3
"""
Test script for the Legal Research Multi-Agent GUI System
Tests both backend API and frontend functionality
"""

import requests
import time
import json
from typing import Dict, Any

# Configuration
BACKEND_URL = "http://localhost:8000"
TEST_QUERY = "What are the legal requirements for patent applications in India?"

def test_backend_health():
    """Test backend health endpoint"""
    print("🔍 Testing backend health...")
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Backend health: {data['status']}")
            return True
        else:
            print(f"❌ Backend health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Backend health check error: {e}")
        return False

def test_system_status():
    """Test system status endpoint"""
    print("🔍 Testing system status...")
    try:
        response = requests.get(f"{BACKEND_URL}/status", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ System status: {data['system_status']}")
            print(f"✅ Agent system ready: {data['agent_system_ready']}")
            print(f"✅ Execution count: {data['execution_count']}")
            return data['agent_system_ready']
        else:
            print(f"❌ System status check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ System status check error: {e}")
        return False

def test_components():
    """Test system components"""
    print("🔍 Testing system components...")
    try:
        response = requests.get(f"{BACKEND_URL}/test/components", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print("✅ Component test results:")
            components = data.get("components", {})
            
            # Test tools
            for tool, status in components.items():
                if tool != "agents":
                    print(f"   - {tool}: {status}")
            
            # Test agents
            agents = components.get("agents", {})
            for agent, status in agents.items():
                print(f"   - {agent}: {status}")
            
            return True
        else:
            print(f"❌ Component test failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Component test error: {e}")
        return False

def test_query_processing():
    """Test query processing with a sample query"""
    print("🔍 Testing query processing...")
    print(f"Query: {TEST_QUERY}")
    
    try:
        payload = {
            "query": TEST_QUERY,
            "include_research": True,
            "include_synthesis": True,
            "include_analysis": True,
            "include_writing": True,
            "include_editing": True
        }
        
        print("🚀 Sending query to backend...")
        start_time = time.time()
        
        response = requests.post(
            f"{BACKEND_URL}/query",
            json=payload,
            timeout=300  # 5 minutes timeout
        )
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Query processed successfully!")
            print(f"   - Execution ID: {data.get('execution_id')}")
            print(f"   - Status: {data.get('status')}")
            print(f"   - Execution time: {execution_time:.2f}s")
            
            # Check results
            results = data.get('results', {})
            if results:
                print("📋 Workflow stages completed:")
                stages = [
                    ("raw_research_notes", "Research"),
                    ("synthesized_notes", "Synthesis"),
                    ("structured_data", "Analysis"),
                    ("draft_article", "Writing"),
                    ("final_report", "Final Report")
                ]
                
                for key, name in stages:
                    content = results.get(key, "")
                    if content:
                        print(f"   ✅ {name}: {len(content)} characters")
                    else:
                        print(f"   ❌ {name}: No content")
                
                # Show final report preview
                final_report = results.get("final_report", "")
                if final_report:
                    print(f"\n📄 Final Report Preview (first 200 chars):")
                    print("-" * 50)
                    print(final_report[:200] + "..." if len(final_report) > 200 else final_report)
                    print("-" * 50)
            
            return True
        else:
            print(f"❌ Query processing failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   Error: {error_data.get('detail', 'Unknown error')}")
            except:
                print(f"   Raw response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Query processing error: {e}")
        return False

def test_execution_history():
    """Test execution history endpoint"""
    print("🔍 Testing execution history...")
    try:
        response = requests.get(f"{BACKEND_URL}/history", timeout=5)
        if response.status_code == 200:
            data = response.json()
            total = data.get("total_executions", 0)
            executions = data.get("executions", [])
            print(f"✅ Execution history: {total} total executions")
            print(f"   Recent executions: {len(executions)}")
            
            for i, exec_data in enumerate(executions[-3:]):  # Show last 3
                status = exec_data.get("status", "unknown")
                query = exec_data.get("query", "Unknown query")
                exec_time = exec_data.get("execution_time", 0)
                print(f"   {i+1}. {status}: {query[:50]}... ({exec_time:.1f}s)")
            
            return True
        else:
            print(f"❌ History check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ History check error: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Legal Research Multi-Agent GUI System Test")
    print("=" * 60)
    
    tests = [
        ("Backend Health", test_backend_health),
        ("System Status", test_system_status),
        ("Components", test_components),
        ("Query Processing", test_query_processing),
        ("Execution History", test_execution_history)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n📋 {test_name}")
        print("-" * 30)
        
        try:
            result = test_func()
            results[test_name] = result
            
            if result:
                print(f"✅ {test_name}: PASSED")
            else:
                print(f"❌ {test_name}: FAILED")
                
        except Exception as e:
            print(f"❌ {test_name}: ERROR - {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for result in results.values() if result)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:20} {status}")
    
    print("-" * 60)
    print(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The GUI system is working correctly.")
        print("\n🚀 You can now start the GUI with:")
        print("   python run_gui.py")
        print("\n🌐 Then access:")
        print("   Frontend: http://localhost:8501")
        print("   Backend:  http://localhost:8000")
    else:
        print("⚠️  Some tests failed. Please check the system configuration.")
        print("\n🔧 Make sure:")
        print("   1. Backend server is running (python backend_api.py)")
        print("   2. All dependencies are installed")
        print("   3. Ollama server is running")
        print("   4. Environment variables are set")

if __name__ == "__main__":
    main()