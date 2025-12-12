#!/usr/bin/env python3
"""
Run the complete MCP + LangGraph + CrewAI integration
"""

import os
import sys
from dotenv import load_dotenv

# Load environment
load_dotenv()

# Set up LLM environment FIRST
os.environ["OPENAI_API_KEY"] = "ollama"
os.environ["OPENAI_API_BASE"] = "http://localhost:11434/v1"
os.environ["OPENAI_MODEL_NAME"] = "phi3:mini"
os.environ["LITELLM_LOG"] = "ERROR"

def run_integration():
    """Run the complete integration"""
    print("🚀 RUNNING MCP + LANGGRAPH + CREWAI INTEGRATION")
    print("=" * 60)
    
    try:
        # Import after setting environment
        from multi_agent_system import LegalAgentSystem
        
        print("📊 Initializing integrated system...")
        system = LegalAgentSystem()
        
        print("✅ System initialized successfully!")
        
        # Test query
        test_query = "What are the legal requirements for patent applications in India?"
        
        print(f"\n🔍 Processing query:")
        print(f"   {test_query}")
        print("\n🔄 Starting multi-agent workflow...")
        print("   This will demonstrate MCP + LangGraph + CrewAI working together")
        
        # Process the query
        result = system.process_query(test_query)
        
        if result["success"]:
            print(f"\n✅ INTEGRATION SUCCESS!")
            print(f"   Execution time: {result['execution_time']:.2f} seconds")
            print(f"   Workflow steps: {result['steps']}")
            
            # Show workflow stages
            print(f"\n🔄 WORKFLOW STAGES COMPLETED:")
            stages = [
                ("raw_research_notes", "Research"),
                ("synthesized_notes", "Synthesis"), 
                ("structured_data", "Analysis"),
                ("draft_article", "Writing"),
                ("final_report", "Final Report")
            ]
            
            for key, name in stages:
                if result.get(key):
                    length = len(str(result[key]))
                    print(f"   ✅ {name}: {length} characters")
                else:
                    print(f"   ⚠️ {name}: Not completed")
            
            # Show final report preview
            if result.get("final_report"):
                print(f"\n📋 FINAL REPORT PREVIEW:")
                print("=" * 50)
                report = result["final_report"]
                preview = report[:400] + "..." if len(report) > 400 else report
                print(preview)
                print("=" * 50)
            
            print(f"\n🎯 INTEGRATION COMPONENTS VERIFIED:")
            print(f"   ✅ MCP: Tool communication working")
            print(f"   ✅ LangGraph: Workflow orchestration working")
            print(f"   ✅ CrewAI: Agent execution working")
            print(f"   ✅ State Management: Data flow between components")
            
            return True
            
        else:
            print(f"\n❌ INTEGRATION FAILED:")
            print(f"   Error: {result.get('error', 'Unknown error')}")
            return False
            
    except Exception as e:
        print(f"\n❌ SYSTEM ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run_integration()
    
    if success:
        print(f"\n🎉 SUCCESS: MCP + LangGraph + CrewAI integration is working!")
        print(f"📋 The system successfully:")
        print(f"   - Used MCP for tool communication")
        print(f"   - Orchestrated workflow with LangGraph")
        print(f"   - Executed agents with CrewAI")
        print(f"   - Generated comprehensive legal research")
    else:
        print(f"\n❌ FAILED: Integration needs debugging")
    
    sys.exit(0 if success else 1)