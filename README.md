# RAG Document Q&A Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that lets users upload a PDF and ask questions about it. The app retrieves relevant chunks from the document and generates accurate answers using LLaMA 3.1.

**Live Demo:** https://rag-chatbot-3w3tefjafepxavxdxmnuhm.streamlit.app/

## How It Works

1. User uploads a PDF document
2. The PDF is split into chunks using LangChain's text splitter
3. Chunks are embedded into vectors using HuggingFace (`all-MiniLM-L6-v2`)
4. Vectors are stored in a FAISS vector database
5. User asks a question — the most relevant chunks are retrieved
6. LLaMA 3.1 (via Groq) generates an answer based on retrieved chunks only

## Tech Stack

- **LangChain** — RAG pipeline orchestration
- **HuggingFace Embeddings** — local text embeddings (`all-MiniLM-L6-v2`)
- **FAISS** — vector database for similarity search
- **Groq (LLaMA 3.1)** — LLM for answer generation
- **Streamlit** — frontend UI
- **PyMuPDF** — PDF text extraction

## Features

- Upload any text-based PDF (up to 10MB)
- Ask multiple questions in a chat interface
- Answers are grounded in the document only
- Clear chat and upload new PDF without restarting
- Deployed and accessible via public URL

## Run Locally

```bash
git clone https://github.com/vardhanarunima-oss/rag-chatbot.git
cd rag-chatbot
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the root folder:
GROQ_API_KEY=your_groq_key_here

Run the app:
```bash
streamlit run app.py
```

## Project Structure

rag-chatbot/

├── app.py              # Streamlit frontend + app logic

├── rag_pipeline.py     # RAG pipeline (indexing + retrieval + generation)

├── requirements.txt

└── README.md