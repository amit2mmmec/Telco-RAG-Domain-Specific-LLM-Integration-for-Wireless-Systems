# 📡 5G Strategic Intent Engine (DeepSeek-R1 + Private RAG)

An AI-powered reasoning engine architected for **3GPP Standards Analysis (Release 18/19)** and **Telecom Architectural Compliance**. This project implements a **Local-First RAG (Retrieval-Augmented Generation)** pipeline to process complex 5G specifications while ensuring 100% data sovereignty.



## 🚀 Key Innovation: Hallucination Mitigation
Unlike standard LLMs that may "hallucinate" Information Element (IE) names based on probabilistic training data, this engine enforces a **"Context-First" data hierarchy**. 

**Case Study:** When queried about undocumented Rel-19 Inter-CU Mobility IEs:
- **General Mode:** Confidently generated a non-existent IE (`interCU MobilityTriggering`).
- **RAG Mode (Verified):** Corrected the output by identifying that the uploaded spec did not yet contain the definition, preventing critical engineering errors.

## 🏗️ Technical Stack
- **Reasoning Model:** DeepSeek-R1 (8B) running locally via **Ollama**.
- **Embedding Model:** `mxbai-embed-large` for high-density technical retrieval.
- **Orchestration:** LangChain (LCEL) with Hybrid-Mode logic.
- **Vector Database:** ChromaDB (Persistent Local Store).
- **Interface:** Streamlit with "Hybrid Knowledge" toggles.

## 🛠️ System Architecture
The application follows a modular pipeline designed for technical accuracy:
1. **Multi-Modal Ingestion:** Supports PDF and DOCX (3GPP technical reports).
2. **Semantic Chunking:** Utilizes `RecursiveCharacterTextSplitter` with 150-token overlap to maintain protocol context.
3. **Reasoning-Base Retrieval:** Injects top-K technical chunks into the DeepSeek-R1 "Chain of Thought" prompt.
4. **Audit Loop:** Compares internal LLM knowledge against the "Source of Truth" (uploaded specs).



## ⚙️ Installation & Setup

### 1. Prerequisites
Install [Ollama](https://ollama.com/) and pull the necessary models:
```bash
ollama pull deepseek-r1:8b
ollama pull mxbai-embed-large




# Clone the repository
git clone [https://github.com/amit2mmmec/Telco-RAG-Domain-Specific-LLM-Integration-for-Wireless-Systems.git)
cd deepseek_3GPP_Engine

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: .\venv\Scripts\activate

# Install lean dependencies
pip install -r requirements.txt



#Supports both Local Document chunks(RAG) & Internal Deepseek training data <Toggle On/Off>
streamlit run Engine_Hybrid.py

#Supports only Local Document chunks(RAG)
streamlit run Engine.py
