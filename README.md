# Sapphire Consultancy Pvt Ltd - RAG Chatbot (Streamlit & Python)

This Streamlit application implements a complete Retrieval-Augmented Generation (RAG) chatbot for **Sapphire Consultancy Pvt Ltd**.

## 🚀 How to Run Locally with Python & Streamlit

### Step 1: Clone or Copy Project
1. Create a project directory:
   ```bash
   mkdir sapphire_rag_chatbot
   cd sapphire_rag_chatbot
   ```
2. Save `app.py` and `requirements.txt` into the folder.
3. Create a folder named `pdf_knowledge_base` and place your 9-10 company PDF files inside.

### Step 2: Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Set Your Gemini API Key
- On Linux/macOS:
  ```bash
  export GEMINI_API_KEY="your_api_key_here"
  ```
- On Windows PowerShell:
  ```powershell
  $env:GEMINI_API_KEY="your_api_key_here"
  ```

### Step 4: Launch Streamlit App
```bash
streamlit run app.py
```

Open http://localhost:8501 in your web browser!
