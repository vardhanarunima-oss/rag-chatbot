import os
from dotenv import load_dotenv
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

load_dotenv()

# ── STAGE 1: INDEXING ──────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text


def build_vector_store(pdf_path: str) -> FAISS:
    text = extract_text_from_pdf(pdf_path)

    if not text.strip():
        raise ValueError("This PDF appears to be empty or contains only scanned images. Please upload a text-based PDF.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=300)
    chunks = splitter.split_text(text)

    if not chunks:
        raise ValueError("Could not extract any text chunks from this PDF.")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store


# ── STAGE 2 + 3: RETRIEVAL + GENERATION ───────────────────────────────────────

def get_answer(vector_store: FAISS, question: str) -> str:
    # retrieve the 4 most relevant chunks
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(question)
    
    # join chunks into one context block
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # build prompt manually
    prompt = f"""You are a helpful assistant. Answer the question using only the context below.
If the answer is not in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}

Answer:"""
    
    # send to Gemini
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    response = llm.invoke(prompt)
    return response.content