import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="DeepSeek 5G Engine", layout="wide")
st.title("🧠 DeepSeek-R1: 5G Strategic Intent Engine")

DB_PATH = "./telco_vector_db"
embedding_model = OllamaEmbeddings(model="mxbai-embed-large")

# --- SIDEBAR ---
with st.sidebar:
    st.header("Proprietary Knowledge")
    
    # 1. DEFINE the variable here
    uploaded_files = st.file_uploader("Upload 3GPP Specs (PDF/DOCX)", 
                                     type=["pdf", "docx"], 
                                     accept_multiple_files=True)
    
    # 2. Use it ONLY inside this button block
    if st.button("Index Documents") and uploaded_files:
        with st.spinner("Processing documents locally..."):
            all_docs = []
            for f in uploaded_files:
                temp_path = f"temp_{f.name}"
                with open(temp_path, "wb") as tmp:
                    tmp.write(f.getbuffer())
                
                # Smart Loader
                if f.name.endswith('.pdf'):
                    loader = PyPDFLoader(temp_path)
                else:
                    loader = Docx2txtLoader(temp_path)
                
                all_docs.extend(loader.load())
                os.remove(temp_path)
            
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            chunks = splitter.split_documents(all_docs)
            vector_db = Chroma.from_documents(chunks, embedding_model, persist_directory=DB_PATH)
            st.success(f"Done! {len(uploaded_files)} files indexed.")

    # --- Database Status Check ---
    st.markdown("---")
    if os.path.exists(DB_PATH):
        db_check = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
        data = db_check.get()
        if data['metadatas']:
            sources = set([os.path.basename(m['source']) for m in data['metadatas']])
            st.subheader("Indexed Files:")
            for s in sources:
                st.caption(f"📄 {s.replace('temp_', '')}")
        else:
            st.info("Database is empty.")

# --- MAIN INTERFACE ---
intent = st.text_area("Engineering Design Intent:")

if intent:
    if os.path.exists(DB_PATH):
        with st.spinner("DeepSeek-R1 is reasoning..."):
            llm = ChatOllama(model="deepseek-r1:8b", temperature=0.1)
            vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
            retriever = vector_db.as_retriever(search_kwargs={"k": 5})

            template = """You are a Senior 5G Technical Architect. Use the context to answer.
            Context: {context}
            Question: {question}"""
            
            prompt = ChatPromptTemplate.from_template(template)
            chain = ({"context": retriever, "question": RunnablePassthrough()} 
                     | prompt | llm | StrOutputParser())
            
            st.markdown("### 📋 Automated Engineering Proposal")
            st.write(chain.invoke(intent))
    else:
        st.warning("Upload documents in the sidebar first!")
