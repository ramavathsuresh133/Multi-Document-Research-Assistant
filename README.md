# Multi-Document Research Assistant (RAG)

A beginner-friendly **Retrieval-Augmented Generation (RAG)** app built with **Python + Streamlit**.  
Upload multiple PDFs, ask a question, and the app retrieves the most relevant text chunks using **FAISS** + **Sentence-Transformers embeddings**, then generates an answer using **Flan-T5**.

---

## Features

- Upload **multiple PDF documents**
- Extract text with **PyPDFLoader**
- Chunking with **RecursiveCharacterTextSplitter** (chunk_size=500, chunk_overlap=100)
- Embeddings with **`sentence-transformers/all-MiniLM-L6-v2`**
- Vector search with **FAISS**
- Retrieval QA with **LangChain RetrievalQA**
  - Retrieves **top 3** relevant chunks
  - Returns **answer + source documents**
- Streamlit UI with:
  - Spinners while processing
  - Clear warnings/errors
  - **Session state caching** (documents processed once per session)
  - Basic **chat history**

---

## Tech Stack

- **Python**
- **Streamlit** (UI)
- **LangChain** (RAG pipeline)
- **FAISS** (vector database)
- **Hugging Face Transformers** (LLM: `google/flan-t5-base`)
- **Sentence-Transformers** (embeddings: `sentence-transformers/all-MiniLM-L6-v2`)

---

## Project Structure

```text
Multi-Document Research Assistant(RAG)/
├─ app.py              # Streamlit UI
├─ rag_pipeline.py     # Core RAG logic (load → split → embed → FAISS → RetrievalQA)
├─ utils.py            # Helper functions (save uploads, previews, hashing)
├─ requirements.txt
└─ README.md
```

---

## Installation

### 1) Create and activate a virtual environment (recommended)

**Windows (PowerShell):**

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

> First run will download Hugging Face models (can take a few minutes).

---

## How to Run

From the project folder:

```bash
streamlit run app.py
```

Then open the Streamlit URL shown in your terminal (usually `http://localhost:8501`).

---

## Example Usage

1. Open the app.
2. Upload **one or more** PDF files in the sidebar.
3. Click **Process documents**.
4. Type a question, e.g.:
   - “What are the main conclusions across these documents?”
   - “Summarize the methodology used in the papers.”
5. Click **Get answer**.
6. Review:
   - The generated answer
   - The top matching source chunks (first 300 characters shown)

---

## Screenshots

> Add screenshots here.

- `docs/screenshots/upload.png`
- `docs/screenshots/answer.png`

---

## Future Improvements

- Better PDF parsing for scanned documents (OCR via Tesseract)
- Persist FAISS index to disk for reuse across sessions
- Add citations with exact page/line references
- Add “document selector” and metadata filters
- Support DOCX, TXT, and web pages

---

## Author

Built by **Suresh Rathod**.

