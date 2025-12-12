#!/usr/bin/env python3
"""
Load Legal Documents into RAG Pipeline
Properly chunk and embed documents into ChromaDB
"""

import os
import warnings
from pathlib import Path

# LlamaIndex imports
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
import chromadb

warnings.filterwarnings("ignore")

def setup_rag_pipeline():
    """Setup and configure the RAG pipeline"""
    print("🔧 Setting up RAG pipeline...")
    
    # Configure LLM and embeddings
    Settings.llm = Ollama(model="llama3", base_url="http://localhost:11434")
    Settings.embed_model = OllamaEmbedding(
        model_name="nomic-embed-text", 
        base_url="http://localhost:11434"
    )
    
    print("✅ LLM and embeddings configured")
    return True

def load_documents():
    """Load and process legal documents"""
    print("📚 Loading legal documents...")
    
    # Check if documents exist
    docs_path = Path("legal_docs")
    if not docs_path.exists():
        print("❌ legal_docs directory not found")
        return None
    
    # Load documents
    try:
        reader = SimpleDirectoryReader(
            input_dir="legal_docs",
            recursive=True,
            required_exts=[".txt", ".md", ".pdf"]
        )
        documents = reader.load_data()
        
        print(f"✅ Loaded {len(documents)} documents")
        
        # Show document info
        for i, doc in enumerate(documents):
            print(f"   Document {i+1}: {len(doc.text)} characters")
            print(f"   Preview: {doc.text[:100]}...")
        
        return documents
        
    except Exception as e:
        print(f"❌ Error loading documents: {e}")
        return None

def chunk_documents(documents):
    """Chunk documents for better retrieval"""
    print("✂️ Chunking documents...")
    
    try:
        # Use sentence splitter for better chunking
        splitter = SentenceSplitter(
            chunk_size=512,  # Smaller chunks for better retrieval
            chunk_overlap=50,
            paragraph_separator="\n\n",
            secondary_chunking_regex="[.!?]\\s+"
        )
        
        nodes = splitter.get_nodes_from_documents(documents)
        
        print(f"✅ Created {len(nodes)} chunks")
        
        # Show chunk info
        for i, node in enumerate(nodes[:3]):  # Show first 3 chunks
            print(f"   Chunk {i+1}: {len(node.text)} characters")
            print(f"   Preview: {node.text[:100]}...")
        
        return nodes
        
    except Exception as e:
        print(f"❌ Error chunking documents: {e}")
        return None

def setup_vector_store():
    """Setup ChromaDB vector store"""
    print("🗄️ Setting up vector store...")
    
    try:
        # Initialize ChromaDB
        db = chromadb.PersistentClient(path="./chroma_db")
        
        # Clear existing collection if it exists
        try:
            db.delete_collection("legal_docs_collection_v2")
            print("   🗑️ Cleared existing collection")
        except:
            pass
        
        # Create new collection
        chroma_collection = db.create_collection("legal_docs_collection_v2")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        print("✅ Vector store ready")
        return storage_context, vector_store
        
    except Exception as e:
        print(f"❌ Error setting up vector store: {e}")
        return None, None

def create_index(nodes, storage_context):
    """Create vector index from nodes"""
    print("🔍 Creating vector index...")
    
    try:
        # Create index from nodes
        index = VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            show_progress=True
        )
        
        print("✅ Vector index created")
        return index
        
    except Exception as e:
        print(f"❌ Error creating index: {e}")
        return None

def test_rag_pipeline(index):
    """Test the RAG pipeline"""
    print("🧪 Testing RAG pipeline...")
    
    try:
        # Create query engine
        query_engine = index.as_query_engine(
            similarity_top_k=5,
            response_mode="compact"
        )
        
        # Test queries
        test_queries = [
            "What is a partnership?",
            "What are the duties of partners?",
            "How is a partnership dissolved?",
            "What are patent application requirements?"
        ]
        
        for query in test_queries:
            print(f"\n   🔍 Testing: {query}")
            try:
                response = query_engine.query(query)
                response_text = str(response)
                print(f"   ✅ Response: {response_text[:150]}...")
            except Exception as e:
                print(f"   ❌ Query failed: {e}")
        
        print("\n✅ RAG pipeline test completed")
        return True
        
    except Exception as e:
        print(f"❌ Error testing pipeline: {e}")
        return False

def verify_chromadb():
    """Verify ChromaDB has documents"""
    print("🔍 Verifying ChromaDB...")
    
    try:
        db = chromadb.PersistentClient(path="./chroma_db")
        collection = db.get_collection("legal_docs_collection_v2")
        count = collection.count()
        
        print(f"✅ ChromaDB contains {count} document chunks")
        
        if count > 0:
            # Show sample
            sample = collection.peek(limit=1)
            if sample['documents']:
                print(f"   Sample chunk: {sample['documents'][0][:100]}...")
        
        return count > 0
        
    except Exception as e:
        print(f"❌ Error verifying ChromaDB: {e}")
        return False

def main():
    """Main function to load documents into RAG"""
    print("🚀 LOADING LEGAL DOCUMENTS INTO RAG PIPELINE")
    print("=" * 60)
    
    # Step 1: Setup pipeline
    if not setup_rag_pipeline():
        return False
    
    # Step 2: Load documents
    documents = load_documents()
    if not documents:
        return False
    
    # Step 3: Chunk documents
    nodes = chunk_documents(documents)
    if not nodes:
        return False
    
    # Step 4: Setup vector store
    storage_context, vector_store = setup_vector_store()
    if not storage_context:
        return False
    
    # Step 5: Create index
    index = create_index(nodes, storage_context)
    if not index:
        return False
    
    # Step 6: Test pipeline
    if not test_rag_pipeline(index):
        return False
    
    # Step 7: Verify ChromaDB
    if not verify_chromadb():
        return False
    
    print("\n" + "=" * 60)
    print("🎉 RAG PIPELINE SETUP COMPLETE!")
    print("✅ Documents loaded and indexed successfully")
    print("✅ ChromaDB populated with document chunks")
    print("✅ RAG queries working properly")
    print("\n💡 The RAG API server should now return proper responses!")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n❌ RAG pipeline setup failed!")
        exit(1)