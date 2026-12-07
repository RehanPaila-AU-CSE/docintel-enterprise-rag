# DocIntel AI — Enterprise Document Intelligence Assistant (RAG)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B.svg)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-orange.svg)](https://www.trychroma.com)
[![Google GenAI SDK](https://img.shields.io/badge/Google%20GenAI-3.8%20Flash-4285F4.svg)](https://aistudio.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A portfolio-grade Retrieval-Augmented Generation (RAG) application demonstrating production data ingestion, chunking trade-offs, vector similarity search, context grounding safeguards, and exact page-level citations.

---

## 🏛️ Architecture Overview

```mermaid
flowchart TD
    UserDoc[User Uploads PDF] --> Extract[Text Extraction pypdf]
    Extract --> Chunk[Sliding Window Chunking\nConfigurable Size & Overlap]
    Chunk --> EmbedDoc[Gemini gemini-embedding-001\ntask_type: RETRIEVAL_DOCUMENT]
    EmbedDoc --> Chroma[(ChromaDB Persistent Store)]
    
    UserQuery[User Query] --> EmbedQuery[Gemini gemini-embedding-001\ntask_type: RETRIEVAL_QUERY]
    EmbedQuery --> VectorSearch[ChromaDB Cosine Similarity Search Top-K]
    Chroma --> VectorSearch
    VectorSearch --> Context[Retrieved Chunks + Page Metadata]
    Context --> GroundingPrompt[Strict Grounding Prompt]
    UserQuery --> GroundingPrompt
    GroundingPrompt --> GeminiGen[Gemini 3.8 Flash Generation]
    GeminiGen --> UI[Streamlit UI: Answer + Citations + Chunk Inspector]
```

---

## 💡 Key Engineering Highlights

### 1. Hybrid Architecture (Cloud + Local Offline)
- **Local Ollama Mode:** $0 cost, unlimited rate limits, and 100% offline privacy using `nomic-embed-text` (768d) and `gemma4:12b`.
- **Cloud Gemini Mode:** High-scale processing using `gemini-embedding-001` (3072d) and `gemini-3.8-flash` / `gemma-4-26b-a4b-it`.
- **ChromaDB Namespace Isolation:** Separate collections (`docintel_local` vs `pdf_knowledge_base`) prevent dimension mixing.

### 2. Sliding Window Chunking & Provenance
- Rather than naive fixed-character splitting, the chunker maintains an overlapping window (`chunk_size=800`, `overlap=150`) to preserve phrase integrity across window boundaries.
- Every chunk retains metadata tracking: `filename`, `page`, `chunk_index`, and character count.

### 2. Dual-Embedding Task Types
Utilizes the official Google GenAI SDK (`google-genai`) with semantic task distinction:
- **`RETRIEVAL_DOCUMENT`**: Formulates passage representations optimized for passive indexing.
- **`RETRIEVAL_QUERY`**: Asymmetric embedding fine-tuned to map user interrogatives into the same latent vector space.

### 3. Vector Similarity with ChromaDB
- Local serverless persistent vector database using HNSW indexing.
- Employs **Cosine Distance** to rank retrieved passages and present human-interpretable similarity percentages (e.g. `92.4% match`).

### 4. Hallucination Safeguards & Source Grounding
- Uses a strict system prompt instructing **Gemini 3.8 Flash** to answer exclusively from the provided context.
- Explicit fallback mechanism: If facts are not grounded in the retrieved text, the model returns:
  `"I cannot find that information in the provided document."`
- Cites exact document pages and chunk indices for every response.

---

## 📁 Repository Structure

```
.
├── app.py                      # Streamlit UI & interaction layer
├── core/
│   ├── __init__.py
│   └── rag_engine.py          # RAG orchestration: extraction, chunking, embeddings, ChromaDB, generation
├── scripts/
│   └── generate_sample_pdf.py  # Multi-page enterprise security policy PDF generator
├── tests/
│   ├── conftest.py            # Test discovery and path resolution
│   └── test_rag.py            # Unit tests for chunking, edge cases, and extraction
├── sample_enterprise_policy.pdf # Pre-built 3-page test document
├── requirements.txt            # Production dependencies
├── .env.example                # Sample environment file
└── README.md                   # Technical documentation
```

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/<your-username>/rag-document-assistant.git
cd rag-document-assistant

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Credentials

Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

You can either:
- Create a `.env` file:
  ```bash
  cp .env.example .env
  # Add: GEMINI_API_KEY=your_actual_key
  ```
- Or enter your key interactively in the Streamlit sidebar.

### 3. Generate Sample PDF (Optional)

```bash
python scripts/generate_sample_pdf.py
```
*(A pre-generated `sample_enterprise_policy.pdf` is already provided in the repository).*

### 4. Run the Application

```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🧪 Running Automated Tests

Run the test suite to verify extraction, chunking bounds, and metadata mapping:

```bash
pytest tests/ -v
```

---

## ☁️ Free Cloud Deployment (Streamlit Community Cloud)

Deploy your application live for tech recruiters in under 3 minutes:

1. **Commit your code to GitHub**:
   ```bash
   git add .
   git commit -m "feat: complete enterprise RAG assistant"
   git remote add origin https://github.com/<your-username>/rag-doc-assistant.git
   git branch -M main
   git push -u origin main
   ```

2. **Deploy on Streamlit**:
   - Go to [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
   - Click **New app** $\rightarrow$ select your repository, branch (`main`), and file (`app.py`).
   - Click **Advanced settings** $\rightarrow$ **Secrets**, and add:
     ```toml
     GEMINI_API_KEY = "your-google-ai-studio-api-key"
     ```
   - Click **Deploy**!
