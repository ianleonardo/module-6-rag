# IMDA & Telecom Wiring Knowledge Hub - Advanced RAG

An advanced stateless Retrieval-Augmented Generation (RAG) system developed to query multiple technical guides:
1. **IMDA IoT Cyber Security Guide** (`docs/imda-iot-cyber-security-guide.pdf`)
2. **Code of Practice for Telecom Wiring Work 2024** (`docs/Code-of-Practice--for-Telecom-Wiring-Work-2024.pdf`)

It features local vector storage via ChromaDB, a FastAPI backend, and a premium web interface providing an **Execution Trace** tab with real-time agent timeline tracking.

---

## Advanced Architecture Features

- **Dynamic Query Rewriting**: If the initial vector search similarity is low (`< 0.5`), the system calls the LLM to rewrite the query into an optimized, keyword-rich search prompt and retries the retrieval.
- **Cohere Rerank-v3**: Retrieved chunks are reranked using Cohere's state-of-the-art `rerank-english-v3.0` model to sort segments by relevance before feeding context to the LLM.
- **Web Search Grounding Fallback**: If the top matching score is still `< 0.5` after rewriting and reranking, the RAG engine queries DuckDuckGo for the topic and uses the grounded search snippets to formulate an answer (restricted strictly to the telecom/IoT security domain).
- **Page-Level Document Citations**: Answers generated from local documents automatically cite the source file and page, e.g. `[Code-of-Practice--for-Telecom-Wiring-Work-2024.pdf, Page 10]`. Answers generated from web grounding cite the original website URLs.
- **Visual Trace Timeline**: Shows a detailed step-by-step trace of every query execution inside the UI, color-coded by timeline actions (`REASON`, `ACT`, `OBSERVE`).

---

## Setup & Execution

### 1. Set Up Environment Variables

Rename `.env.example` to `.env` (or update your existing `.env` file) to add both Google Gemini and Cohere API keys:

```env
GEMINI_API_KEY=AIzaSy...
COHERE_API_KEY=your_cohere_api_key_here
```

*Note: If `COHERE_API_KEY` is omitted, the reranker stage will be automatically and gracefully skipped.*

### 2. Activate Virtual Environment

The virtual environment `.venv` is pre-configured and dependencies (including BeautifulSoup4 for web scraping) are installed.

To activate the virtual environment:

```bash
source .venv/bin/activate
```

---

## How to Run

### 1. Index Both PDF Guides

Ingest and index both document guides into ChromaDB:

```bash
python ingest.py
```

### 2. Run Automated Verification Tests

Verify the RAG engine pipeline and guardrails using the test suite:

```bash
python test_rag.py
```

### 3. Start the Web Server

Launch the local FastAPI server:

```bash
python main.py
```

Open your browser and navigate to:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## UI Views

- **Conversation View**: Premium dark-mode chat card to ask questions.
- **Execution Trace View**: Timeline view rendering the steps the agent performed (e.g. classification, vector queries, similarity checks, rewrite triggers, reranking scores, web groundings).
- **RAG Inspection Panel (Sidebar)**: List of active documents with checkmark status badges, active model dropdown selection controls, and expandable source text blocks.