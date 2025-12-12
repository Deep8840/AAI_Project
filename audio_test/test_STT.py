import streamlit as st
import os
import tempfile
import requests  # <-- Hum ab seedha requests use karenge (No SDK Headache)
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Nyaya-Sahayak Interface", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .stApp {background-color: #0E1117; color: white;}
    .stTextInput > div > div > input {color: white;}
    .stButton>button {background-color: #4CAF50; color: white; border-radius: 5px;}
    </style>
    """, unsafe_allow_html=True)

st.title("⚖ Nyaya-Sahayak: Intelligent Courtroom Agent")

# --- SIDEBAR: CONTROLS ---
with st.sidebar:
    st.header("🎛 System Controls")
    api_dg = st.text_input("Deepgram API Key", type="password")
    api_gemini = st.text_input("Gemini API Key", type="password")
    
    st.markdown("---")
    st.header("📂 Evidence Locker")
    uploaded_doc = st.file_uploader("Upload Case File (PDF)", type=["pdf"])
    process_doc = st.button("Analyze Document")

# --- STATE MANAGEMENT ---
if "transcript" not in st.session_state:
    st.session_state.transcript = ""
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "doc_summary" not in st.session_state:
    st.session_state.doc_summary = "No document loaded."

# --- LOGIC 1: DOCUMENT PROCESSOR ---
if process_doc and uploaded_doc and api_gemini:
    with st.spinner("🕵 Reading Evidence File..."):
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_doc.read())
                tmp_path = tmp_file.name
            
            loader = PyPDFLoader(tmp_path)
            pages = loader.load_and_split()
            
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_gemini)
            vector_store = FAISS.from_documents(pages, embeddings)
            st.session_state.vector_store = vector_store
            
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=api_gemini)
            summary = llm.invoke(f"Summarize this legal document in 3 bullet points: {pages[0].page_content}")
            st.session_state.doc_summary = summary.content
            
            st.success("✅ Evidence Loaded!")
            
        except Exception as e:
            st.error(f"Error processing doc: {e}")

# --- UI LAYOUT ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🔴 Live Hearing Feed")
    
    audio_input = st.file_uploader("🎤 Microphone Input (Upload Audio)", type=["mp3", "wav"])
    
    if audio_input and st.button("▶ Process Audio Segment"):
        if not api_dg:
            st.error("Deepgram Key Required")
        else:
            try:
                with st.spinner("Listening & Transcribing (Direct API)..."):
                    
                    # --- THE UNIVERSAL FIX (Using Requests) ---
                    # SDK version errors ko bypass karne ke liye direct API hit kar rahe hain
                    url = "https://api.deepgram.com/v1/listen"
                    
                    # Parameters (Query String)
                    params = {
                        "model": "nova-2",
                        "language": "en-IN", # Indian English
                        "smart_format": "true",
                        "diarize": "true"
                    }
                    
                    headers = {
                        "Authorization": f"Token {api_dg}",
                        "Content-Type": "audio/*" # Accepts wav, mp3, etc automatically
                    }
                    
                    # Send Audio Data
                    response = requests.post(
                        url, 
                        params=params, 
                        headers=headers, 
                        data=audio_input.getvalue()
                    )
                    
                    # --- PARSING RESPONSE ---
                    if response.status_code == 200:
                        data = response.json()
                        current_text = ""
                        
                        # Safe Parsing Logic
                        if 'results' in data and 'channels' in data['results']:
                            alternatives = data['results']['channels'][0]['alternatives'][0]
                            if 'paragraphs' in alternatives:
                                for p in alternatives['paragraphs']['paragraphs']:
                                    speaker = p['speaker']
                                    text = ' '.join([s['text'] for s in p['sentences']])
                                    current_text += f"*Speaker {speaker}:* {text}\n\n"
                            else:
                                current_text = alternatives['transcript']
                        
                        st.session_state.transcript = current_text
                        st.success("Transcription Complete!")
                    else:
                        st.error(f"Deepgram Error {response.status_code}: {response.text}")

            except Exception as e:
                st.error(f"Connection Error: {str(e)}")
                
    st.info(st.session_state.transcript if st.session_state.transcript else "Waiting for audio...")

with col2:
    st.subheader("🧠 Agent Insights")
    
    with st.expander("📄 Evidence Context", expanded=True):
        st.markdown(st.session_state.doc_summary)
    
    st.markdown("### Ask the Agent")
    user_query = st.text_input("Ex: Does the audio match the FIR?")
    
    if st.button("Ask Agent"):
        if not api_gemini:
            st.error("Gemini Key Required")
        elif not st.session_state.transcript:
            st.warning("Please upload audio first.")
        else:
            with st.spinner("Analyzing..."):
                context_doc = ""
                if st.session_state.vector_store:
                    docs = st.session_state.vector_store.similarity_search(user_query)
                    context_doc = docs[0].page_content
                    
                prompt = f"""
                You are a Courtroom Assistant.
                1. EVIDENCE CONTEXT: {context_doc}
                2. LIVE TRANSCRIPT: {st.session_state.transcript}
                USER QUESTION: {user_query}
                Analyze if the live transcript aligns with the evidence.
                """
                
                llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", google_api_key=api_gemini)
                response = llm.invoke(prompt)
                st.write(response.content)