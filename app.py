"""
DocIntel AI | Enterprise Retrieval-Augmented Generation (RAG) System
=====================================================================
A portfolio-grade RAG application powered by:
- Google GenAI SDK (text-embedding-004 + gemini-2.5-flash)
- ChromaDB Persistent Vector Store
- Sliding Window Chunking with Page-Level Citations
- Strict Grounding Safeguards to Eliminate Hallucinations
"""

import os
import io
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables if available
load_dotenv()

from core.rag_engine import DocIntelRAG, extract_and_chunk

# ==========================================
# PAGE CONFIGURATION & STYLING
# ==========================================
st.set_page_config(
    page_title="DocIntel AI | Enterprise RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Premium Enterprise Custom CSS
st.markdown(
    """
    <style>
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.05) 0%, rgba(15, 118, 110, 0.05) 100%);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 15px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.06);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f766e;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 600;
        margin-top: 4px;
    }

    /* Citation Badges */
    .citation-badge {
        display: inline-block;
        background-color: #f0fdf4;
        color: #166534;
        border: 1px solid #bbf7d0;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 4px;
    }

    .similarity-pill {
        display: inline-block;
        background-color: #ecfeff;
        color: #0e7490;
        border: 1px solid #a5f3fc;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Architecture Pills */
    .tech-pill {
        display: inline-block;
        background-color: #f1f5f9;
        color: #334155;
        border: 1px solid #cbd5e1;
        border-radius: 9999px;
        padding: 3px 12px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# HEADER & SYSTEM STATUS
# ==========================================
col_title, col_badges = st.columns([3, 2])
with col_title:
    st.title("📄 DocIntel RAG Assistant")
    st.caption("Enterprise Document Intelligence with Google GenAI, ChromaDB & Exact Source Grounding")

with col_badges:
    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div>
            <span class='tech-pill'>Gemini 2.5 Flash</span>
            <span class='tech-pill'>text-embedding-004</span>
            <span class='tech-pill'>ChromaDB HNSW</span>
            <span class='tech-pill'>pypdf Sliding-Window</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# SIDEBAR: CREDENTIALS & INGESTION
# ==========================================
with st.sidebar:
    st.header("🔑 1. API Configuration")
    env_key = os.environ.get("GEMINI_API_KEY", "")
    
    if env_key:
        api_key = env_key
        st.success("API Key loaded from environment / .env")
        with st.expander("Override API Key"):
            override_key = st.text_input("New API Key:", type="password", help="Enter custom Google AI Studio key")
            if override_key.strip():
                api_key = override_key.strip()
    else:
        api_key = st.text_input(
            "Enter Gemini API Key:",
            type="password",
            help="Get your free API key from https://aistudio.google.com/",
        )
        if not api_key:
            st.warning("⚠️ Provide a Gemini API Key to enable embeddings and question answering.")
            st.markdown("[Get a free key from Google AI Studio →](https://aistudio.google.com/)")

    st.markdown("---")

    # Initialize RAG Engine
    rag_engine: DocIntelRAG | None = None
    if api_key:
        try:
            rag_engine = DocIntelRAG(api_key=api_key, db_path="./chroma_db")
        except Exception as e:
            st.error(f"Initialization Error: {e}")

    st.header("📥 2. Document Ingestion")
    
    # Document source: Upload or Preloaded Sample
    uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"], help="Select a PDF to extract, chunk, and index")
    
    sample_pdf_path = "sample_enterprise_policy.pdf"
    has_sample = os.path.exists(sample_pdf_path)
    
    load_sample = False
    if has_sample:
        if st.button("📄 Load Preloaded Enterprise Policy PDF", help="Instantly index sample 3-page policy document for rapid recruiter testing"):
            load_sample = True

    # Chunking Trade-Off Sliders
    st.markdown("#### ⚙️ Chunking Parameters")
    chunk_size = st.slider(
        "Chunk Size (characters)",
        min_value=300,
        max_value=2000,
        value=800,
        step=50,
        help="Larger chunks retain broader semantic context but may dilute specific vector similarity. Smaller chunks are pinpoint accurate but risk losing context.",
    )
    overlap = st.slider(
        "Chunk Overlap (characters)",
        min_value=0,
        max_value=400,
        value=150,
        step=25,
        help="Maintains continuity between split passages to prevent cutting mid-sentence or mid-thought.",
    )
    top_k = st.slider(
        "Top-K Chunks to Retrieve",
        min_value=1,
        max_value=8,
        value=3,
        help="Number of most similar vector passages injected into the Gemini 2.5 Flash context window.",
    )

    # Ingestion Trigger
    if uploaded_file and st.button("⚡ Index Uploaded PDF", type="primary"):
        if not rag_engine:
            st.error("Please configure a valid Gemini API Key first.")
        else:
            with st.spinner("Extracting text, generating embeddings & indexing into ChromaDB..."):
                try:
                    num_chunks = rag_engine.index_document(
                        uploaded_file,
                        filename=uploaded_file.name,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                    st.success(f"Successfully indexed **{num_chunks}** chunks from `{uploaded_file.name}`!")
                    st.rerun()
                except Exception as ex:
                    st.error(f"Indexing Failed: {ex}")

    if load_sample and rag_engine:
        with st.spinner("Indexing preloaded enterprise security policy..."):
            try:
                with open(sample_pdf_path, "rb") as f:
                    num_chunks = rag_engine.index_document(
                        f,
                        filename="sample_enterprise_policy.pdf",
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                st.success(f"Indexed **{num_chunks}** chunks from `sample_enterprise_policy.pdf`!")
                st.rerun()
            except Exception as ex:
                st.error(f"Sample Indexing Failed: {ex}")

    st.markdown("---")
    st.header("🗄️ 3. Database Maintenance")
    if rag_engine:
        stats = rag_engine.get_stats()
        st.markdown(f"**Indexed Documents:** {stats['total_documents']}")
        st.markdown(f"**Total Chunks:** {stats['total_chunks']}")
        
        if st.button("🗑️ Reset / Clear Vector DB", help="Deletes all chunks from local ChromaDB storage"):
            rag_engine.reset_database()
            st.warning("ChromaDB collection cleared.")
            st.rerun()

# ==========================================
# MAIN CONTENT AREA
# ==========================================

# Display High-Level Diagnostic Metrics
stats = rag_engine.get_stats() if rag_engine else {"total_documents": 0, "total_chunks": 0}
m_col1, m_col2, m_col3, m_col4 = st.columns(4)

with m_col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{stats['total_documents']}</div>
            <div class="metric-label">Indexed Documents</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m_col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{stats['total_chunks']}</div>
            <div class="metric-label">Vector Chunks</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m_col3:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-value">Cosine</div>
            <div class="metric-label">Vector Metric (HNSW)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m_col4:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-value">004 / 2.5</div>
            <div class="metric-label">Embed / LLM Models</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Tabs Navigation
tab_qa, tab_kb, tab_arch = st.tabs([
    "💬 Question Answering & Grounding",
    "📚 Vector Knowledge Base Explorer",
    "🏗️ Architecture & Recruiter Showcase",
])

# ----------------------------------------------------------------------
# TAB 1: QUESTION ANSWERING & GROUNDING
# ----------------------------------------------------------------------
with tab_qa:
    st.subheader("Context-Grounded Q&A")
    st.write(
        "Ask questions about your uploaded documents. Responses are strictly grounded on retrieved context blocks "
        "to prevent hallucination, with explicit page number citations."
    )

    # Quick test question chips if sample document is indexed
    sample_loaded = "sample_enterprise_policy.pdf" in stats.get("documents", [])
    selected_sample_query = None
    if sample_loaded:
        st.markdown("**💡 Quick Test Prompts (from Preloaded Policy):**")
        q_cols = st.columns(3)
        with q_cols[0]:
            if st.button("🔐 Encryption standards at rest?"):
                selected_sample_query = "What encryption standard is required for data at rest and how often are keys rotated?"
        with q_cols[1]:
            if st.button("🚨 Incident response SLA?"):
                selected_sample_query = "What is the SIRT alert SLA for a suspected vector poisoning or P1 incident?"
        with q_cols[2]:
            if st.button("🗑️ Data retention & AI safeguards?"):
                selected_sample_query = "What is the retention rule for RAG vector embeddings and what disclaimer must the AI return for unverified guidelines?"

    default_query_text = selected_sample_query or ""
    query = st.text_input(
        "Enter your query about the indexed documents:",
        value=default_query_text,
        placeholder="e.g. What are the mandatory encryption standards and authentication requirements?",
    )

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        submit_query = st.button("🔍 Search & Generate Answer", type="primary")

    if (submit_query or selected_sample_query) and query.strip():
        if not api_key:
            st.error("Please enter a Gemini API Key in the sidebar.")
        elif stats["total_chunks"] == 0:
            st.warning("The knowledge base is empty. Please upload a PDF or click 'Load Preloaded Enterprise Policy PDF' in the sidebar.")
        else:
            with st.spinner("Retrieving cosine-similar chunks & generating context-grounded response with Gemini 2.5 Flash..."):
                try:
                    result = rag_engine.generate_grounded_answer(query=query.strip(), n_results=top_k)
                    
                    st.markdown("### 💡 Grounded Answer")
                    st.markdown(result["answer"])

                    # Display Source Citations Summary
                    retrieved_chunks = result["retrieved_chunks"]
                    if retrieved_chunks:
                        st.markdown("#### 📌 Source Citations")
                        badges_html = "".join([
                            f"<span class='citation-badge'>📄 {c.filename} — Page {c.page} (Chunk {c.chunk_index + 1})</span>"
                            for c in retrieved_chunks
                        ])
                        st.markdown(badges_html, unsafe_allow_html=True)

                        # Detailed Chunks Inspection Expander
                        with st.expander(f"🔎 Inspect Retrieved Context Chunks ({len(retrieved_chunks)} Chunks)", expanded=True):
                            for idx, chunk in enumerate(retrieved_chunks):
                                c_col1, c_col2 = st.columns([3, 1])
                                with c_col1:
                                    st.markdown(f"**Chunk #{chunk.chunk_index + 1}** — Source: `{chunk.filename}` (Page {chunk.page})")
                                with c_col2:
                                    st.markdown(
                                        f"<span class='similarity-pill'>Cosine Similarity: {chunk.similarity_score * 100:.1f}%</span>",
                                        unsafe_allow_html=True,
                                    )
                                st.info(chunk.text)

                        # Full Prompt Transparency Expander for Recruiters
                        with st.expander("🛠️ Inspect Grounding Prompt Sent to Gemini 2.5 Flash"):
                            st.code(result["prompt"], language="markdown")

                except Exception as ex:
                    st.error(f"Generation error: {ex}")

# ----------------------------------------------------------------------
# TAB 2: VECTOR KNOWLEDGE BASE EXPLORER
# ----------------------------------------------------------------------
with tab_kb:
    st.subheader("📚 ChromaDB Vector Chunks Explorer")
    st.write("Browse all currently indexed chunks, token character counts, and page mappings stored inside the local ChromaDB persistent collection.")

    if not rag_engine or stats["total_chunks"] == 0:
        st.info("No chunks indexed yet. Upload a PDF document in the sidebar to populate the vector collection.")
    else:
        chunks_list = rag_engine.list_all_chunks()
        st.write(f"Displaying **{len(chunks_list)}** total stored vector embeddings:")
        
        filter_doc = st.selectbox(
            "Filter by Document:",
            options=["All Documents"] + stats["documents"],
        )

        filtered_chunks = (
            chunks_list
            if filter_doc == "All Documents"
            else [c for c in chunks_list if c["filename"] == filter_doc]
        )

        for c in filtered_chunks:
            with st.expander(f"📄 {c['filename']} | Page {c['page']} | Chunk #{c['chunk_index'] + 1} ({c['char_count']} chars)"):
                st.write(c["full_text"])

# ----------------------------------------------------------------------
# TAB 3: ARCHITECTURE & RECRUITER SHOWCASE
# ----------------------------------------------------------------------
with tab_arch:
    st.subheader("🏗️ Production RAG Architectural Design")
    st.markdown(
        """
        This project demonstrates the core engineering decisions required in a production-grade Retrieval-Augmented Generation pipeline:

        ### 1. Ingestion & Chunking Trade-Offs
        - **Sliding Window Chunking**: Rather than splitting blindly by character count, our chunker cleans whitespace, segments into overlapping windows (`chunk_size=800`, `overlap=150`), and preserves page-level provenance.
        - **Granularity vs. Dilution**: Large chunks preserve broad context but dilute semantic focus. Small chunks yield high cosine similarity matches but miss surrounding narrative context. The sidebar sliders allow interactive tuning of these trade-offs.

        ### 2. Embedding Asymmetry (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`)
        - `google-genai` provides specialized task types for `text-embedding-004`:
          - **`RETRIEVAL_DOCUMENT`**: Optimized for encoding passive document passages.
          - **`RETRIEVAL_QUERY`**: Asymmetric embedding fine-tuned to map user interrogatives into the same latent manifold as the corresponding answers.

        ### 3. Vector Similarity & Storage via ChromaDB
        - Persistent local vector database utilizing HNSW (Hierarchical Navigable Small World) indexing configured with **Cosine Distance** (`1 - cosine_distance` similarity).
        - Metadata indexing retains `page`, `filename`, and `chunk_index` for exact traceability.

        ### 4. Grounding & Anti-Hallucination Prompt Engineering
        - Strict prompting mandates that if a fact is not present in the retrieved context, the LLM must explicitly reply:
          `'I cannot find that information in the provided document.'`
        - Generated responses cite exact page numbers and document versions.

        ### 5. Production Cloud Deployment
        - Ready for one-click deployment to **Streamlit Community Cloud** or containerized deployment with Docker.
        - Secrets managed securely via `st.secrets` / environment variables.
        """
    )
