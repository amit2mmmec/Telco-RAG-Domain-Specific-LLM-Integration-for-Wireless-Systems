import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Page Configuration
st.set_page_config(page_title="DeepSeek 5G Engine", layout="wide")
st.title("🧠 DeepSeek-R1: 5G Strategic Intent Engine")

# Path for local data storage
DB_PATH = "./telco_vector_db"

# Initialize local models
embedding_model = OllamaEmbeddings(model="mxbai-embed-large")
llm = ChatOllama(model="deepseek-r1:8b", temperature=0.1)

# --- SIDEBAR: KNOWLEDGE MANAGEMENT ---
with st.sidebar:
    st.header("Proprietary Knowledge")
    
    # Toggle for Knowledge Mode
    knowledge_mode = st.toggle("Use Uploaded Specifications", value=True, help="If OFF, DeepSeek will use its internal training data.")

    uploaded_files = st.file_uploader("Upload 3GPP Specs (PDF/DOCX)", 
                                     type=["pdf", "docx"], 
                                     accept_multiple_files=True)
    
    if st.button("Index Documents") and uploaded_files:
        with st.spinner("Processing documents locally..."):
            all_docs = []
            for f in uploaded_files:
                temp_path = f"temp_{f.name}"
                with open(temp_path, "wb") as tmp:
                    tmp.write(f.getbuffer())
                
                # Smart Loader based on file extension
                if f.name.endswith('.pdf'):
                    loader = PyPDFLoader(temp_path)
                else:
                    loader = Docx2txtLoader(temp_path)
                
                all_docs.extend(loader.load())
                os.remove(temp_path) # Clean up temp files immediately
            
            # Split into semantic chunks
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            chunks = splitter.split_documents(all_docs)
            
            # Persist to local vector store
            vector_db = Chroma.from_documents(chunks, embedding_model, persist_directory=DB_PATH)
            st.success(f"Successfully indexed {len(uploaded_files)} files!")

    # --- Database Health Check ---
    st.markdown("---")
    st.subheader("Database Status")
    db_ready = False
    if os.path.exists(DB_PATH):
        db_check = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
        data = db_check.get()
        if data['ids']:
            db_ready = True
            sources = set([os.path.basename(m['source']) for m in data['metadatas']])
            st.success(f"✅ {len(sources)} Files in Local Brain")
            for s in sources:
                st.caption(f"📄 {s.replace('temp_', '')}")
        else:
            st.warning("⚠️ Database is currently empty.")
    else:
        st.info("ℹ️ No database found. Upload docs to begin RAG.")

# --- MAIN INTERFACE: REASONING ---
intent = st.text_area("Engineering Design Intent:", 
                      height=150,
                      placeholder="e.g., 'Analyze the evolution of LTM (L1/L2 Triggered Mobility) from Rel-18 to Rel-19.'")

if intent:
    with st.spinner("DeepSeek-R1 is reasoning..."):
        # LOGIC: Check if we should use RAG or Fallback to General Knowledge
        if knowledge_mode and db_ready:
            # PATH A: RAG (Retrieval-Augmented Generation)
            vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
            retriever = vector_db.as_retriever(search_kwargs={"k": 5})

            template = """You are a Senior 5G Technical Architect. Use the provided 3GPP context to answer the user request.
            If the context is insufficient, explicitly state that you are supplementing with internal knowledge.
            
            Context: {context}
            User Intent: {question}
            """
            prompt = ChatPromptTemplate.from_template(template)
            
            chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt | llm | StrOutputParser()
            )
            
            st.info("📡 Using Local Knowledge Base (RAG Mode)")
            st.markdown("### 📋 Automated Engineering Proposal")
            st.write(chain.invoke(intent))
            
        else:
            # PATH B: DIRECT INFERENCE (Standard LLM Fallback)
            if knowledge_mode and not db_ready:
                st.warning("Toggle is ON but no docs are indexed. Falling back to General Knowledge.")
            else:
                st.info("🧠 Using DeepSeek Internal Knowledge (General Mode)")
            
            response = llm.invoke(intent)
            st.markdown("### 📋 General Standards Analysis")
            st.write(response.content)

# --- CLEANUP / FOOTER ---
st.markdown("---")
st.caption("Running Locally: DeepSeek-R1 (8B) | mxbai-embed-large | ChromaDB")
