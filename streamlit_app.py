import os
import glob
import requests
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ==========================================
# SAPPHIRE CONSULTANCY PVT LTD - RAG CHATBOT
# ==========================================

st.set_page_config(
    page_title="Sapphire Consultancy Chatbot",
    page_icon="https://sapphire.co/front-assets/images/favicon.ico",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
[data-testid="stSidebar"] {
    display: none;
}

[data-testid="collapsedControl"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #475569;
        margin-bottom: 20px;
    }
    .recommend-box {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        padding: 12px;
        border-radius: 8px;
        font-size: 0.85rem;
        color: #166534;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# App Title & Header
st.markdown('<div class="main-header"><img src="https://sapphire.co/front-assets/images/logo/logo-dark.png"/>...</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI Assistant — Containing Knowledge about Sapphire Consultancy Pvt.</div>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.title("⚙️ RAG Settings & Ollama LLM")

st.sidebar.markdown("### 🎯 Optimal Settings for 24 PDFs:")
st.sidebar.markdown("""
<div class="recommend-box">
• <b>LLM Model</b>: Ollama llama3.2:1b<br>
• <b>Chunk Size</b>: 600 chars<br>
• <b>Chunk Overlap</b>: 100 chars<br>
• <b>Top K Chunks</b>: 4-5<br>
• <b>Temperature</b>: 0.1 - 0.2 (Factually strict & accurate)
</div>
""", unsafe_allow_html=True)

ollama_url = st.sidebar.text_input("🦙 Ollama Host URL", value="http://localhost:11434")
ollama_model = st.sidebar.text_input("🤖 Ollama Model", value="llama3.2:1b")

pdf_folder = st.sidebar.text_input("📁 PDF Knowledge Base Folder", value="./pdf_knowledge_base")
chunk_size = st.sidebar.slider("📏 Chunk Size (Chars)", min_value=200, max_value=1500, value=600, step=100)
chunk_overlap = st.sidebar.slider("🔄 Chunk Overlap (Chars)", min_value=0, max_value=300, value=100, step=20)
top_k = st.sidebar.slider("🔍 Top K Chunks to Retrieve", min_value=1, max_value=8, value=4)
temperature = st.sidebar.slider("🌡️ Temperature (0.0 = Strict, 1.0 = Creative)", min_value=0.0, max_value=1.0, value=0.2, step=0.05)

st.sidebar.info(f"🦙 Ollama connected at {ollama_url} using model {ollama_model}. Run 'ollama run {ollama_model}' locally!")

# Helper for Ollama generation
def query_ollama(prompt_text, system_prompt, model_name="llama3.2:1b", temp=0.2):
    try:
        url = f"{ollama_url}/api/chat"
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_text}
            ],
            "stream": False,
            "options": {"temperature": temp}
        }
        res = requests.post(url, json=payload, timeout=90)
        if res.status_code == 200:
            return res.json()["message"]["content"]
        else:
            return f"⚠️ Ollama Error (HTTP {res.status_code}): {res.text}. Ensure model '{model_name}' is pulled (ollama pull {model_name})."
    except Exception as e:
        return f"⚠️ Ollama Connection Error: {str(e)}. Ensure Ollama server is running on port 11434 (ollama run {model_name})."

# Function to load and parse PDFs from folder
@st.cache_resource(show_spinner=False)
def load_and_index_pdfs(folder_path, _chunk_size, _chunk_overlap):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
        return None, [], "Folder created. Please place PDF files inside."
    
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    if not pdf_files:
        return None, [], f"No PDF files found in {folder_path}."

    all_texts = []
    doc_metas = []

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        try:
            reader = PdfReader(pdf_path)
            raw_text = ""
            for idx, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    raw_text += text + ""
            
            if raw_text:
                all_texts.append(raw_text)
                doc_metas.append({"source": filename, "pages": len(reader.pages)})
        except Exception as e:
            st.warning(f"Error loading {filename}: {e}")

    if not all_texts:
        return None, [], "No readable text extracted from PDFs."

    # Text Splitting
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=_chunk_size,
        chunk_overlap=_chunk_overlap,
        separators=["", "", " ", ""]
    )
    
    chunks = []
    metadatas = []
    
    for idx, text in enumerate(all_texts):
        split_chunks = text_splitter.split_text(text)
        meta = doc_metas[idx]
        for c in split_chunks:
            chunks.append(c)
            metadatas.append(meta)

    # Embeddings & Vector Store (using HuggingFace all-MiniLM-L6-v2)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(texts=chunks, embedding=embeddings, metadatas=metadatas)

    return vector_store, doc_metas, f"Indexed {len(pdf_files)} PDFs into {len(chunks)} chunks."

# Load Vector Database Button
with st.sidebar:
    st.markdown("---")
    if st.button("🚀 Load / Re-index Knowledge Base", use_container_width=True):
        st.cache_resource.clear()

with st.spinner("Indexing PDF Knowledge Base..."):
    vector_store, doc_metas, status_msg = load_and_index_pdfs(pdf_folder, chunk_size, chunk_overlap)

st.sidebar.info(status_msg)

if doc_metas:
    with st.sidebar.expander("📚 Loaded Documents", expanded=False):
        for doc in doc_metas:
            st.write(f"• **{doc['source']}** ({doc['pages']} pages)")

# Session Chat State
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Welcome to Sapphire Consultancy Pvt Ltd! I am your AI assistant. Ask me anything about our company!"}
    ]

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask about Sapphire Consultancy (e.g. Tell about Sapphire services?)..."):
    # Render User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve & Generate Answer via Ollama llama3.2:1b
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            retrieved_context = ""
            sources = []

            if vector_store:
                docs_and_scores = vector_store.similarity_search_with_score(prompt, k=top_k)
                for doc, score in docs_and_scores:
                    retrieved_context += f"--- Source Document: {doc.metadata['source']} ---{doc.page_content}"
                    sources.append({"source": doc.metadata['source'], "content": doc.page_content, "score": score})

            system_instruction = f"""You are the official AI Assistant for Sapphire Consultancy Pvt Ltd.
Answer the user's question directly, accurately, and succinctly using ONLY the provided document context below.

CRITICAL FORMATTING INSTRUCTIONS:
- Give a clear, direct, synthesized final answer.
- Do NOT output raw chunk headers, source tags, or say 'Retrieval Answer:'.
- State facts directly (e.g. "Sapphire Consulting Services was established in 2005 by Zuhair Siddiqui...").
- Keep tone professional and accurate.
- You are an AI assistant for Sapphire Consultancy. Only answer questions related to Sapphire Consultancy. If a user asks anything unrelated (e.g., weather, cooking recipes, cricket, fifa, wwe, football, cars, traffic, movies, or general knowledge), politely respond: "I'm sorry, but I can only assist with questions related to Sapphire Consultancy.".

KNOWLEDGE BASE CONTEXT:
{retrieved_context if retrieved_context else 'No document chunks retrieved.'}
"""

            answer_text = query_ollama(prompt, system_instruction, model_name=ollama_model, temp=temperature)

            st.markdown(answer_text)

            if sources:
                with st.expander("📎 View Source Citations", expanded=False):
                    for idx, src in enumerate(sources):
                        st.markdown(f"**[{idx+1}] Document:** **{src['source']}** (Similarity Score: {src['score']:.3f})")
                        st.caption(f"Excerpt: {src['content']}")

            st.session_state.messages.append({"role": "assistant", "content": answer_text})
