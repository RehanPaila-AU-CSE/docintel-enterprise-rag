"""
DocIntel AI | Enterprise Retrieval-Augmented Generation (RAG) System
=====================================================================
A production-grade Hybrid RAG application powered by:
- Unified Vector Storage: Single ChromaDB collection (docintel_db) for all PDFs
- Local AI Mode: 100% offline, $0 cost via Ollama (nomic-embed-text + gemma4:12b)
- Cloud AI Mode: Google GenAI SDK (gemini-3.8-flash / gemma-4-26b-a4b-it)
- Document Management: Real-time per-document inspection and deletion
- Query History & Auditing: Persistent Q&A tracking and management
"""

import os
import io
import importlib
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables if available
load_dotenv(override=True)

import core.rag_engine
importlib.reload(core.rag_engine)
from core.rag_engine import (
    DocIntelRAG,
    extract_and_chunk,
    load_history,
    delete_history_entry,
    clear_all_history,
    get_system_config,
    set_system_config,
)

# ==========================================
# PAGE CONFIGURATION & STYLING
# ==========================================
st.set_page_config(
    page_title="DocIntel AI | Enterprise RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Enterprise CSS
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
        margin-bottom: 4px;
    }

    .model-badge {
        display: inline-block;
        background-color: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# SIDEBAR: BACKEND, CREDENTIALS & INGESTION
# ==========================================
with st.sidebar:
    st.header("🌐 Inference Backend")
    system_cfg = get_system_config()
    saved_provider = system_cfg.get("provider", "ollama")
    default_backend_idx = 1 if saved_provider == "gemini" else 0

    backend = st.radio(
        "Select Engine:",
        options=["Ollama (Local - Free & Unlimited)", "Gemini API (Cloud)"],
        index=default_backend_idx,
        help="Switch between 100% offline local AI (Ollama) and Google's cloud API"
    )
    is_local = "Ollama" in backend
    current_selected_provider = "ollama" if is_local else "gemini"

    # Save to shared config if provider changed
    if current_selected_provider != saved_provider:
        set_system_config(provider=current_selected_provider)

    if is_local:
        st.success("💻 Local Engine Active — $0 cost, unlimited quota, 100% offline.")
        api_key = None
        st.markdown("#### 🤖 Local Model Configuration")
        saved_local_model = system_cfg.get("local_model", "gemma4:12b")
        local_model_options = ["gemma4:12b", "qwen2.5-coder:14b"]
        local_idx = local_model_options.index(saved_local_model) if saved_local_model in local_model_options else 0
        selected_model = st.selectbox(
            "Local LLM Model:",
            options=local_model_options,
            index=local_idx,
            help="Models running locally on your Mac via Ollama"
        )
        if selected_model != saved_local_model:
            set_system_config(local_model=selected_model)
        embed_label = "nomic-embed-text (768d)"
    else:
        st.header("🔑 1. API Configuration")
        load_dotenv(override=True)
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        
        if env_key:
            api_key = env_key
            st.success("✅ API Key active (loaded from `.env`)")
            with st.expander("Update / Change API Key"):
                new_key = st.text_input("Replace API Key:", type="password", help="Enter new Google AI Studio key")
                if st.button("💾 Update .env File"):
                    if new_key.strip():
                        with open(".env", "w") as f:
                            f.write(f'GEMINI_API_KEY="{new_key.strip()}"\n')
                        os.environ["GEMINI_API_KEY"] = new_key.strip()
                        st.success("Updated .env!")
                        st.rerun()
        else:
            api_key_input = st.text_input(
                "Enter Gemini API Key:",
                type="password",
                help="Get your free API key from https://aistudio.google.com/",
            )
            if st.button("💾 Save to .env (Never ask again)", help="Saves your key permanently to local .env file"):
                if api_key_input.strip():
                    with open(".env", "w") as f:
                        f.write(f'GEMINI_API_KEY="{api_key_input.strip()}"\n')
                    os.environ["GEMINI_API_KEY"] = api_key_input.strip()
                    st.success("Saved to .env!")
                    st.rerun()
                else:
                    st.error("Please enter a key first.")
            api_key = api_key_input.strip()
            if not api_key:
                st.warning("⚠️ Provide a Gemini API Key to enable embeddings and question answering.")
                st.markdown("[Get a free key from Google AI Studio →](https://aistudio.google.com/)")

        st.markdown("#### 🤖 Cloud Model Configuration")
        saved_cloud_model = system_cfg.get("cloud_model", "gemini-3.5-flash")
        cloud_model_options = ["gemini-3.5-flash", "gemini-3.8-flash", "gemma-4-26b-a4b-it"]
        cloud_idx = cloud_model_options.index(saved_cloud_model) if saved_cloud_model in cloud_model_options else 0
        selected_model = st.selectbox(
            "LLM Generation Model:",
            options=cloud_model_options,
            index=cloud_idx,
            help="Select which model will synthesize and answer your questions (gemini-3.5-flash is stable; gemma-4 has higher free quota)",
        )
        if selected_model != saved_cloud_model:
            set_system_config(cloud_model=selected_model)
        embed_label = "nomic-embed-text (Unified 768d)"

    st.markdown("---")

    # Initialize Unified RAG Engine
    rag_engine: DocIntelRAG | None = None
    try:
        if is_local:
            rag_engine = DocIntelRAG(
                provider="ollama",
                collection_name="docintel_db",
                generation_model=selected_model,
            )
        elif api_key:
            rag_engine = DocIntelRAG(
                provider="gemini",
                api_key=api_key,
                collection_name="docintel_db",
                generation_model=selected_model,
            )
    except Exception as e:
        st.error(f"Initialization Error: {e}")

    st.header("📥 2. Document Ingestion")
    uploaded_file = st.file_uploader(
        "Upload PDF Document",
        type=["pdf"],
        help="PDF will be embedded locally and saved to the unified database for both Gemini and Local AI",
    )
    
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
        help="Larger chunks retain broader semantic context. Smaller chunks give pinpoint precision.",
    )
    overlap = st.slider(
        "Chunk Overlap (characters)",
        min_value=0,
        max_value=400,
        value=150,
        step=25,
        help="Maintains continuity between split passages to prevent cutting mid-sentence.",
    )
    top_k = st.slider(
        "Top-K Chunks to Retrieve",
        min_value=1,
        max_value=8,
        value=3,
        help=f"Number of most similar vector passages injected into context.",
    )

    # Ingestion Action Triggers
    if uploaded_file and st.button("⚡ Index Uploaded PDF", type="primary"):
        if not rag_engine:
            st.error("Please configure the engine or Gemini API Key first.")
        else:
            with st.spinner("Extracting text, generating embeddings & indexing into unified database..."):
                try:
                    num_chunks = rag_engine.index_document(
                        uploaded_file,
                        filename=uploaded_file.name,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                    st.success(f"Successfully indexed **{num_chunks}** chunks from `{uploaded_file.name}` into unified database!")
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
                st.success(f"Indexed **{num_chunks}** chunks from `sample_enterprise_policy.pdf` into unified database!")
                st.rerun()
            except Exception as ex:
                st.error(f"Sample Indexing Failed: {ex}")

# ==========================================
# HEADER & SYSTEM STATUS
# ==========================================
col_title, col_badges = st.columns([3, 2])
with col_title:
    st.title("📄 DocIntel RAG Assistant")
    st.caption("Unified Document Intelligence with Local + Cloud AI, Single Storage & Full Provenance")

with col_badges:
    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
    mode_pill = "🖥️ Backend: Ollama Local" if is_local else "☁️ Backend: Gemini Cloud"
    st.markdown(
        f"""
        <div>
            <span class='tech-pill'>{mode_pill}</span>
            <span class='tech-pill'>LLM: {selected_model}</span>
            <span class='tech-pill'>Storage: docintel_db</span>
            <span class='tech-pill'>Embed: nomic-embed-text</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# MAIN CONTENT METRICS
# ==========================================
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
            <div class="metric-value">Unified</div>
            <div class="metric-label">Single Vector DB</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m_col4:
    llm_short = selected_model.replace("gemini-", "").replace("-flash", "F").replace("-coder", "C").replace(":12b", " 12B").replace(":14b", " 14B")
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">nomic / {llm_short}</div>
            <div class="metric-label">Embed / LLM Models</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# FIVE INTERACTIVE TABS
# ==========================================
tab_qa, tab_docs, tab_history, tab_kb, tab_arch = st.tabs([
    "💬 Question Answering & Grounding",
    "📁 Document Manager",
    "📜 Q&A History",
    "📚 Vector Knowledge Base Explorer",
    "🏗️ Architecture & Recruiter Showcase",
])

# ----------------------------------------------------------------------
# TAB 1: QUESTION ANSWERING & GROUNDING
# ----------------------------------------------------------------------
with tab_qa:
    st.subheader("Context-Grounded Q&A")
    st.write(
        "Ask questions about any uploaded document. The system retrieves chunks from the **single unified database** "
        f"and synthesizes the answer using **{selected_model}** with strict anti-hallucination safeguards."
    )

    doc_list = rag_engine.list_documents() if rag_engine else []
    doc_filenames = [d["filename"] for d in doc_list]

    col_filter, col_quick = st.columns([1, 2])
    with col_filter:
        doc_filter = st.selectbox(
            "Filter Search Scope:",
            options=["All Documents"] + doc_filenames,
            help="Choose whether to search all indexed documents or restrict to one PDF",
        )

    # Quick test prompt buttons
    has_policy = "sample_enterprise_policy.pdf" in doc_filenames
    selected_sample_query = None
    if has_policy:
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
        if not is_local and not api_key:
            st.error("Please enter a Gemini API Key in the sidebar or switch to Ollama Local mode.")
        elif stats["total_chunks"] == 0:
            st.warning("The knowledge base is empty. Please upload a PDF or click 'Load Preloaded Enterprise Policy PDF' in the sidebar.")
        else:
            with st.spinner(f"Retrieving chunks & generating grounded response with {selected_model}..."):
                try:
                    result = rag_engine.generate_grounded_answer(
                        query=query.strip(),
                        n_results=top_k,
                        filter_filename=doc_filter if doc_filter != "All Documents" else None,
                        save_to_history=True,
                    )
                    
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
                        with st.expander(f"🛠️ Inspect Grounding Prompt Sent to {selected_model}"):
                            st.code(result["prompt"], language="markdown")

                except Exception as ex:
                    err_str = str(ex).lower()
                    if "503" in err_str or "unavailable" in err_str or "high demand" in err_str:
                        st.warning("⚠️ Google Gemini servers are experiencing temporary high demand spikes. Please click **Search & Generate Answer** again or switch to local Ollama.")
                    elif "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
                        st.warning("⚠️ Free API tier rate limit reached. Switch to local Ollama mode to keep querying without limits!")
                    else:
                        st.error(f"Generation error: {ex}")

# ----------------------------------------------------------------------
# TAB 2: DOCUMENT MANAGER (VIEW & DELETE SPECIFIC DOCUMENTS)
# ----------------------------------------------------------------------
with tab_docs:
    st.subheader("📁 Document Manager")
    st.write(
        "Manage all PDFs stored inside the unified **`docintel_db`** collection. "
        "You can inspect per-document chunk counts or delete specific documents without wiping your entire database."
    )

    if not rag_engine or stats["total_documents"] == 0:
        st.info("No documents are currently indexed. Upload a PDF or click 'Load Preloaded Enterprise Policy PDF' in the sidebar.")
    else:
        docs = rag_engine.list_documents()
        st.markdown(f"Currently managing **{len(docs)} document(s)** across **{stats['total_chunks']} total vector chunks**:")

        for d in docs:
            with st.container():
                d_col1, d_col2, d_col3, d_col4 = st.columns([3, 1, 1, 1])
                with d_col1:
                    st.markdown(f"**📄 `{d['filename']}`**")
                    st.caption(f"Pages indexed: {d['page_count']} (Pages: {', '.join(map(str, d['pages_list']))}) | Total characters: {d['total_chars']:,}")
                with d_col2:
                    st.markdown(f"**{d['total_chunks']} chunks**")
                with d_col3:
                    st.markdown("<span class='tech-pill'>docintel_db</span>", unsafe_allow_html=True)
                with d_col4:
                    if st.button(f"🗑️ Delete", key=f"del_doc_{d['filename']}", help=f"Delete all chunks for {d['filename']}"):
                        deleted = rag_engine.delete_document(d["filename"])
                        st.success(f"Removed '{d['filename']}' ({deleted} chunks deleted).")
                        st.rerun()
                st.divider()

        st.markdown("#### ⚠️ Danger Zone")
        if st.button("🗑️ Reset Entire Vector Database", help="Deletes all chunks from local ChromaDB storage"):
            rag_engine.reset_database()
            st.warning("Entire ChromaDB collection cleared.")
            st.rerun()

# ----------------------------------------------------------------------
# TAB 3: Q&A HISTORY (AUDIT TRAIL & DELETE HISTORY)
# ----------------------------------------------------------------------
with tab_history:
    st.subheader("📜 Q&A Query History & Audit Trail")
    st.write("Browse past questions, generated answers, inference models, and citations. You can remove individual entries or clear all history.")

    history_records = load_history()

    h_top1, h_top2 = st.columns([4, 1])
    with h_top1:
        st.write(f"Total Recorded Queries: **{len(history_records)}**")
    with h_top2:
        if history_records and st.button("🧹 Clear All History"):
            clear_all_history()
            st.success("All history cleared!")
            st.rerun()

    if not history_records:
        st.info("No queries have been recorded yet. Ask a question in the first tab to see it logged here.")
    else:
        for idx, item in enumerate(history_records):
            entry_id = item.get("id", str(idx))
            with st.expander(f"💬 {item.get('timestamp', 'N/A')} — {item.get('question', '')[:90]}..."):
                st.markdown(f"**Question:** {item.get('question')}")
                st.markdown(f"**Answer:** {item.get('answer')}")
                
                h_meta1, h_meta2, h_meta3 = st.columns([2, 2, 1])
                with h_meta1:
                    provider_tag = "🖥️ Ollama Local" if item.get("provider") == "ollama" else "☁️ Gemini Cloud"
                    st.markdown(f"<span class='model-badge'>{provider_tag} ({item.get('model', 'unknown')})</span>", unsafe_allow_html=True)
                with h_meta2:
                    sources_count = len(item.get("sources", []))
                    st.caption(f"Citations: {sources_count} chunks")
                with h_meta3:
                    if st.button("🗑️ Delete", key=f"del_hist_{entry_id}"):
                        delete_history_entry(entry_id)
                        st.success("Entry removed from history.")
                        st.rerun()

# ----------------------------------------------------------------------
# TAB 4: VECTOR KNOWLEDGE BASE EXPLORER
# ----------------------------------------------------------------------
with tab_kb:
    st.subheader("📚 ChromaDB Vector Chunks Explorer")
    st.write("Browse all currently indexed chunks, character counts, and page mappings stored inside the unified collection.")

    if not rag_engine or stats["total_chunks"] == 0:
        st.info("No chunks indexed yet. Upload a PDF document in the sidebar to populate the vector collection.")
    else:
        chunks_list = rag_engine.list_all_chunks()
        st.write(f"Displaying **{len(chunks_list)}** total stored vector embeddings in `docintel_db`:")
        
        filter_doc = st.selectbox(
            "Filter by Document:",
            options=["All Documents"] + stats["documents"],
            key="kb_filter_doc",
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
# TAB 5: ARCHITECTURE & RECRUITER SHOWCASE
# ----------------------------------------------------------------------
with tab_arch:
    st.subheader("🏗️ Production Hybrid RAG Architectural Design")
    st.markdown(
        """
        This project demonstrates the core engineering decisions required in a production-grade Retrieval-Augmented Generation pipeline:

        ### 1. Unified Single Vector Database (`docintel_db`)
        - **Upload Once, Query Everywhere:** PDFs are embedded into a single persistent ChromaDB collection (`docintel_db`).
        - **Zero Mismatch:** Both Cloud Gemini and Local Ollama search against the exact same vector index.
        - **Document Management:** Individual documents can be inspected and deleted without wiping the rest of the database.

        ### 2. Zero-Cost, Rate-Limit-Proof Hybrid Execution
        - **Local Ollama Mode:** $0 cost, unlimited requests, and 100% offline privacy using `nomic-embed-text` (768d) and `gemma4:12b`.
        - **Cloud Gemini Mode:** High-scale cloud reasoning using Google's `gemini-3.8-flash` or `gemma-4-26b-a4b-it`.
        - **Seamless Failover:** When free cloud API quotas expire, users switch to local Ollama with a single toggle.

        ### 3. Persistent Auditing & Q&A History
        - All questions, answers, model versions, and citations are tracked persistently in JSON format.
        - Users can inspect their audit log, search past Q&A, and delete individual or all entries.

        ### 4. Sliding Window Chunking & Source Provenance
        - Chunks maintain overlapping windows (`chunk_size=800`, `overlap=150`) to preserve phrase integrity.
        - Metadata indexing retains `page`, `filename`, and `chunk_index` for exact traceability.

        ### 5. Grounding & Anti-Hallucination Prompt Engineering
        - Strict prompting mandates that if a fact is not present in the retrieved context, the LLM must explicitly reply:
          `'I cannot find that information in the provided document.'`
        """
    )
