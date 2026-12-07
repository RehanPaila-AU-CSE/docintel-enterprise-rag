# DocIntel AI — Enterprise Document Intelligence & Agentic Triage System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B.svg)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-orange.svg)](https://www.trychroma.com)
[![n8n Orchestration](https://img.shields.io/badge/n8n-Agentic%20Workflows-EA4B71.svg)](https://n8n.io)
[![Google GenAI SDK](https://img.shields.io/badge/Google%20GenAI-Gemini%203.5%20Flash-4285F4.svg)](https://aistudio.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-grade **Retrieval-Augmented Generation (RAG) and Agentic Workflow Orchestration** platform built with **FastAPI, ChromaDB, Streamlit, and n8n**. It combines hybrid local/cloud inference (Ollama + Google Gemini), unified `768d` vector storage, automated intent & urgency triage, P1 incident ticket escalation, and anti-hallucination confidence gating.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    Client["Client / Slack / Portal / cURL"] -->|"POST /webhook/ask-docintel"| WH["n8n Query Webhook"]
    Admin["Admin / Drive Trigger"] -->|"POST /webhook/ingest-docintel"| WH2["n8n Auto-Ingest Webhook"]
    WH2 -->|"POST /ingest"| FastAPI["FastAPI REST Backend (:8000)"]

    WH --> Classifier["Basic LLM Chain\n(Ollama Primary → Gemini Cloud Failover)"]
    Classifier --> Router{"Switch Router"}

    Router -->|"Casual Greeting\n(needs_rag = false)"| Direct["Respond: Direct Chat"]
    Router -->|"Urgent P1\n(urgency = high)"| UrgentRAG["POST /ask (RAG)"] --> Ticket["Format & Write JSON Ticket to Disk"] --> Escalate["Respond: HIGH_URGENCY_ESCALATED"]
    Router -->|"Policy Query\n(needs_rag = true)"| PrimaryRAG["POST /ask (Ollama Local)"]

    PrimaryRAG -->|"Success"| Gate{"Confidence Gate\n(score >= 0.45)"}
    PrimaryRAG -->|"Error / Offline"| FailoverRAG["POST /ask (Gemini Cloud Failover)"] --> Gate

    Gate -->|"Verified"| Verified["Respond: Cited Answer + Provenance"]
    Gate -->|"Low Confidence"| Blocked["Respond: LOW_CONFIDENCE_BLOCKED"]

    PrimaryRAG <--> FastAPI
    FailoverRAG <--> FastAPI
    UrgentRAG <--> FastAPI
    UI["Streamlit Dashboard (:8501)"] <--> FastAPI
    FastAPI <--> Chroma[("ChromaDB\n(Unified docintel_db 768d)")]
```

---

## 💡 Key Engineering Highlights

### 1. Hybrid Local + Cloud Resilience (Zero-Ollama Cloud Failover)

* **Local Ollama Mode:** $0 cost, unlimited local execution, and offline privacy using `nomic-embed-text` (`768d`) and local LLMs.
* **Cloud Gemini Failover:** Automatically falls back to Google Gemini (`gemini-embedding-001` with `output_dimensionality=768` + `gemini-3.5-flash`) across both **n8n routing** and **FastAPI retrieval** whenever local Ollama is offline or deployed to a cloud server.
* **Unified Single Vector Database (`docintel_db`):** Standardizes both local and cloud embeddings at `768` dimensions so documents indexed locally or in the cloud share a single searchable ChromaDB collection.

### 2. Multi-Layer Agentic Orchestration (`n8n_workflows/`)

* **`02-docintel-rag-pipeline.json` (Triage & Q&A Pipeline):**
  * **Structured Intent & Urgency Classification:** Uses a `Basic LLM Chain` with `Structured Output Parser` (`category`, `urgency`, `needs_rag`) and automatic Ollama -> Gemini model failover.
  * **4-Path Intelligent Routing:**
    1. *Casual Chat:* Answers greetings directly without triggering vector search.
    2. *P1 Urgent Escalation:* Queries policy context, generates a timestamped `INC-...` audit JSON file on disk, and returns an escalation payload.
    3. *Standard RAG + Cloud Failover:* Queries Ollama first, fails over to Gemini if local inference fails, and verifies cosine similarity (`>= 0.45`).
    4. *Anti-Hallucination Guard:* Blocks low-confidence or ungrounded responses instead of fabricating answers.
* **`03-docintel-auto-ingest.json` (Decoupled Ingestion Pipeline):**
  * Exposes `/webhook/ingest-docintel` to automate PDF extraction, sliding-window chunking, and vector indexing into `docintel_db` without interrupting live Q&A traffic.

### 3. Sliding Window Chunking, Provenance & Hallucination Controls

* Overlapping text chunking (`chunk_size=800`, `overlap=150`) preserves semantic context across page boundaries with `filename`, `page`, `chunk_index`, and cosine `similarity_score` metadata.
* Strict grounding system prompt ensures answers rely strictly on retrieved document passages with exact page citations.

---

## 📁 Repository Structure

```text
.
├── api.py                        # FastAPI REST backend (/ask, /ingest, /documents, /health)
├── app.py                        # Streamlit interactive dashboard & chunk provenance inspector
├── core/
│   ├── __init__.py
│   └── rag_engine.py             # Hybrid Ollama/Gemini embeddings, ChromaDB store, grounded generation
├── n8n_workflows/
│   ├── 02-docintel-rag-pipeline.json  # 4-path triage, failover, P1 ticketing & confidence gate workflow
│   └── 03-docintel-auto-ingest.json   # Webhook-triggered PDF chunking & ChromaDB ingestion workflow
├── scripts/
│   └── generate_sample_pdf.py    # Multi-page enterprise security policy PDF generator
├── tests/
│   ├── conftest.py               # Test discovery and path resolution
│   └── test_rag.py               # Unit tests for chunking, edge cases, and extraction
├── sample_enterprise_policy.pdf  # Pre-built 3-page enterprise security policy document
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
└── README.md                     # Technical documentation
```

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/RehanPaila-AU-CSE/docintel-enterprise-rag.git
cd docintel-enterprise-rag

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Credentials

```bash
cp .env.example .env
# Add your Google AI Studio key:
# GEMINI_API_KEY=your_actual_key
```

### 3. Start FastAPI Backend & Streamlit UI

```bash
# Terminal 1: Start FastAPI RAG Server
uvicorn api:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Start Streamlit Dashboard
streamlit run app.py
```

### 4. Import & Activate n8n Workflows

1. Start n8n (e.g., via Docker on `http://localhost:5678`).
2. Import both JSON files from `n8n_workflows/` (`02-docintel-rag-pipeline.json` and `03-docintel-auto-ingest.json`), attach your Google Gemini credential, and click **Publish**.
3. Test the live production webhooks:
```bash
# Auto-Ingest Webhook
curl -s -X POST http://localhost:5678/webhook/ingest-docintel \
  -H "Content-Type: application/json" \
  -d '{"file_path": "/Users/rehan/Documents/RAG/sample_enterprise_policy.pdf"}'

# Query & Triage Webhook
curl -s -X POST http://localhost:5678/webhook/ask-docintel \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the encryption standard at rest?"}'
```

---

## 🧪 Running Automated Tests

```bash
pytest tests/ -v
```
