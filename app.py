import os
import tempfile
import streamlit as st
from rag_pipeline import build_vector_store, get_answer

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📄",
    layout="wide"
)

# ── CUSTOM CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0 0.5rem 0;
    }
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
    }
    .main-header p {
        color: #888;
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ──────────────────────────────────────────────────────────────
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0

# ── HEADER ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📄 Document Q&A Chatbot</h1>
    <p>Upload a PDF and ask questions about it — powered by LangChain + Groq (LLaMA 3.1)</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Document")
    st.markdown("Upload a PDF (max 10MB) to get started.")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        label_visibility="collapsed",
        key=f"uploader_{st.session_state.upload_key}"
    )

    if uploaded_file is not None:
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)

        if file_size_mb > 10:
            st.error("❌ File too large. Maximum size is 10MB.")
        else:
            st.caption(f"📎 {uploaded_file.name} ({file_size_mb:.1f}MB)")

            if st.button("⚡ Process PDF", use_container_width=True, type="primary"):
                with st.spinner("Processing... this takes 10-20 seconds"):
                    try:
                        # save uploaded file to a temp file
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded_file.getvalue())
                            tmp_path = tmp.name

                        vector_store = build_vector_store(tmp_path)
                        os.unlink(tmp_path)  # delete temp file after processing

                        st.session_state.vector_store = vector_store
                        st.session_state.pdf_name = uploaded_file.name
                        st.session_state.chat_history = []
                        st.success("✅ Ready! Ask your questions.")

                    except ValueError as e:
                        st.error(f"❌ {str(e)}")
                    except Exception as e:
                        st.error(f"❌ Failed to process PDF: {str(e)}")

    st.divider()

    if st.session_state.vector_store:
        st.success(f"📖 Loaded: {st.session_state.pdf_name}")

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

        if st.button("📤 Upload New PDF", use_container_width=True):
            st.session_state.vector_store = None
            st.session_state.pdf_name = None
            st.session_state.chat_history = []
            st.session_state.upload_key += 1
            st.rerun()
    else:
        st.info("No document loaded yet.")

    st.divider()
    st.markdown("**How it works:**")
    st.markdown("1. Upload a PDF")
    st.markdown("2. PDF is split into chunks")
    st.markdown("3. Chunks are embedded into vectors")
    st.markdown("4. Your question finds relevant chunks")
    st.markdown("5. LLaMA 3.1 generates the answer")

# ── MAIN CHAT AREA ─────────────────────────────────────────────────────────────
if st.session_state.vector_store:
    for item in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            st.write(item["answer"])

    question = st.chat_input("Ask a question about your document...")

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = get_answer(st.session_state.vector_store, question)
                    st.write(answer)
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer
                    })
                except Exception as e:
                    st.error(f"❌ Failed to get answer: {str(e)}")
else:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style="text-align: center; padding: 3rem 0; color: #888;">
            <div style="font-size: 4rem;">📄</div>
            <h3>No document loaded</h3>
            <p>Upload a PDF from the sidebar to start asking questions.</p>
        </div>
        """, unsafe_allow_html=True)