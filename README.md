# MAS E-Payments User Protection Guidelines Hub - Advanced RAG

An advanced stateless Retrieval-Augmented Generation (RAG) system developed to query regulatory guidelines:
- **MAS E-Payments User Protection Guidelines** (`docs/E-Payments User Protection Guidelines With Effect from 16 December 2024.pdf`)

It features local vector storage via ChromaDB, a FastAPI backend, a premium web interface with a visual **Execution Trace** timeline, and a Ragas-based **System Evaluation** dashboard.

---

## Advanced Architecture Features

- **Topic Classification Guardrail**: Filters out greetings (answered automatically) and off-topic queries. Users are guided strictly to keep queries relevant to e-payments, financial institutions, unauthorized/erroneous transactions, and liability caps.
- **Dynamic Query Rewriting**: If the initial vector search similarity is low (`< 0.5`), the system calls the LLM to rewrite the query into an optimized, keyword-rich search prompt and retries the retrieval.
- **Cohere Rerank-v3**: Retrieved chunks are reranked using Cohere's state-of-the-art `rerank-english-v3.0` model to sort segments by relevance before feeding context to the LLM.
- **Web Search Grounding Fallback**: If the top matching score is still `< 0.5` after rewriting and reranking, the RAG engine queries DuckDuckGo for the topic and uses the grounded search snippets to formulate an answer (restricted strictly to the e-payments/MAS guidelines domain).
- **Page-Level Document Citations**: Answers generated from local documents automatically cite the source file and page, e.g. `[E-Payments User Protection Guidelines With Effect from 16 December 2024.pdf, Page 17]`. Answers generated from web grounding cite the original website URLs.
- **Visual Trace Timeline**: Shows a detailed step-by-step trace of every query execution inside the UI, color-coded by timeline actions (`REASON`, `ACT`, `OBSERVE`).
- **System Evaluation Dashboard**: Connects to Ragas evaluating a 10-question golden dataset against four key RAG metrics: Faithfulness, Answer Relevancy, Context Precision, and Context Recall. It provides a scorecard, weakness analysis (recommending next architecture investments), and a detailed per-question scoring table.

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

The virtual environment `.venv` is pre-configured and dependencies (including Ragas, HuggingFace datasets, and BeautifulSoup4) are installed.

To activate the virtual environment:

```bash
source .venv/bin/activate
```

---

## How to Run

### 1. Index the PDF Guide

Ingest and index the E-Payments guidelines PDF into ChromaDB:

```bash
python ingest.py
```

### 2. Run Automated Verification Tests

Verify the RAG engine pipeline and guardrails using the test suite:

```bash
python test_rag.py
```

### 3. Run Pipeline Evaluation

Trigger Ragas evaluation against the 10-question golden dataset from the command line:

```bash
python evaluator.py
```

### 4. Start the Web Server

Launch the local FastAPI server:

```bash
python main.py
```

Open your browser and navigate to:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## UI Views

- **Conversation View**: Premium dark-mode chat card to ask questions and receive answers.
- **Execution Trace View**: Timeline view rendering the steps the agent performed (e.g. classification, vector queries, similarity checks, rewrite triggers, reranking scores, web groundings).
- **System Evaluation View**: Interactive Ragas metrics dashboard showing overall scorecard averages, weakness recommendations, and an expandable question breakdown table.
- **RAG Inspection Panel (Sidebar)**: List of active documents with checkmark status badges, active model dropdown selection controls, and expandable source text blocks.