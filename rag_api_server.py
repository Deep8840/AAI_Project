import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import warnings
import os

# --- All our LlamaIndex and ChromaDB imports ---
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
import chromadb

warnings.filterwarnings("ignore")

# --- FastAPI App Initialization ---
app = FastAPI()

# --- Pydantic Model for the Request Body ---
# This defines the expected input for our API.
class QueryRequest(BaseModel):
    query: str

# --- Lazy Loading Setup ---
# The RAG pipeline (query_engine) starts as None.
query_engine = None

def _initialize_rag_pipeline():
    """Initializes the heavy RAG pipeline. Called only on the first request."""
    global query_engine
    if query_engine is None:
        print("--- 🧠 LAZY LOADING: Initializing RAG Pipeline now... ---")
        
        # Configure LLM - Priority: 1. Groq (DEFAULT) 2. Ollama (FALLBACK)
        groq_api_key = os.getenv("GROQ_API_KEY")
        if groq_api_key and groq_api_key.strip():
            # PRIORITY 1: Use Groq LLM (DEFAULT when API key available)
            from llama_index.llms.groq import Groq
            Settings.llm = Groq(model=os.getenv("GROQ_MODEL", "llama3-8b-8192"), api_key=groq_api_key)
            print("   🚀 Using Groq LLM for RAG (DEFAULT)")
        else:
            # PRIORITY 2: Fallback to Ollama (when no Groq API key)
            Settings.llm = Ollama(model="llama3", base_url="http://localhost:11434")
            print("   🧠 Using Ollama LLM for RAG (FALLBACK - no Groq API key)")
            
        Settings.embed_model = OllamaEmbedding(
            model_name="nomic-embed-text", base_url="http://localhost:11434"
        )
        
        # Initialize persistent ChromaDB
        db = chromadb.PersistentClient(path="./chroma_db")
        chroma_collection = db.get_or_create_collection("legal_docs_collection_v2")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Check if we have existing data in the collection
        collection_count = chroma_collection.count()
        print(f"   📊 Found {collection_count} existing documents in ChromaDB")
        
        if collection_count > 0:
            # Load existing index from vector store
            print("   ♻️ Loading existing index from persistent storage...")
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store, storage_context=storage_context
            )
        else:
            # Create new index from documents
            print("   📚 No existing data found. Processing documents...")
            from llama_index.core import SimpleDirectoryReader
            from llama_index.core.node_parser import MarkdownNodeParser
            import os
            
            # Check if legal_docs directory exists and has files
            docs_path = "./legal_docs"
            if os.path.exists(docs_path) and os.listdir(docs_path):
                print(f"   📖 Loading documents from {docs_path}")
                documents = SimpleDirectoryReader(docs_path).load_data()
                
                # Parse documents into nodes
                parser = MarkdownNodeParser()
                nodes = parser.get_nodes_from_documents(documents)
                print(f"   🔧 Created {len(nodes)} document chunks")
                
                # Create index and persist to ChromaDB
                index = VectorStoreIndex(nodes, storage_context=storage_context)
                print("   💾 Documents processed and stored in persistent ChromaDB")
            else:
                print("   ⚠️ No documents found in ./legal_docs directory")
                # Create empty index
                index = VectorStoreIndex([], storage_context=storage_context)
        
        # Create retriever and query engine
        retriever = index.as_retriever(similarity_top_k=12)
        auto_merging_retriever = AutoMergingRetriever(
            retriever, storage_context, verbose=False
        )
        query_engine = RetrieverQueryEngine.from_args(auto_merging_retriever)
        print("✅ RAG Pipeline is now loaded and ready.")

# --- API Endpoint Definition ---
@app.post("/query")
def query_rag(request: QueryRequest):
    """
    This is the main API endpoint. It receives a query, ensures the
    RAG pipeline is loaded, gets an answer, and returns it.
    """
    _initialize_rag_pipeline()  # Load the pipeline if it's the first time.

    print(f"API (port 8001) received query: '{request.query}'")
    response = query_engine.query(request.query)

    return {"response": str(response)}

# --- Uvicorn Server Startup ---
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)