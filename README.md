# BOAMP Tender AI Agent 🚀

An intelligent tender acquisition, filtering, and analysis pipeline evolved from an **n8n automation workflow** into a modular **Python / FastAPI** backend, enhanced with **Gemini LLM**, **RAG**, and **Autonomous AI Agents**.

## 🎯 Project Objective
Automate the fetching of French public tenders from the **BOAMP OpenData API**, extract full text from tender PDFs, filter opportunities by CPV codes, departments, and keywords, and leverage AI to score, summarize, and query tender documents.

## 🏗️ Architecture Mapping (n8n BOAMP Workflow ➔ Python)

| n8n Workflow Node | Legacy Responsibility | Python / FastAPI Equivalent | Target Module |
| :--- | :--- | :--- | :--- |
| `Sub_Trigger_BOAMP` | Workflow entry point | FastAPI REST Endpoints | `app/api/tenders.py` |
| `Read_Config` & `Offset` | Fetch target CPVs, departments, keywords & pagination state | Pydantic Settings & State Tracker | `app/core/config.py` |
| `Call_API_BOAMP` + Pagination | Paginated fetching from BOAMP v2.1 API | Async `httpx` BOAMP Client | `app/services/boamp_client.py` |
| `Filter_Market` & `Format_AO` | Filter market types (`TRAVAUX`, `SERVICES`, `FOURNITURES`) & build PDF URLs | Pydantic Data Schemas | `app/schemas/tender.py` |
| `Download_AO_PDF` & `Extract_PDF` | Download tender PDFs & parse raw text | `httpx` + PDF Parser (`pypdf`) | `app/services/pdf_extractor.py` |
| `Code_CPV` & `Counter_Keyword` | Regex 8-digit CPV extraction & keyword frequency counting | Hybrid Regex + **Gemini AI Analyzer** | `app/services/analyzer.py` |
| `Upsert_FluxBOAMP` | Deduplicated storage (`À étudier` vs `En attente`) | SQLite + ChromaDB (Vector Store for RAG) | `app/services/storage.py` |
| `Send_Notification` | Summary report dispatch | Automated Reporting Service | `app/services/notifier.py` |

## 📂 Project Structure
```text
tender-ai-agent/
├── app/
│   ├── agent/      # Autonomous Claude agent, 6 tools, guardrails & tracing
│   ├── api/        # FastAPI route handlers
│   ├── core/       # Configuration & environment settings
│   ├── schemas/    # Pydantic data validation models
│   └── services/   # Business logic (BOAMP API, PDF, Gemini, RAG)
├── data/           # Local sample tender PDFs & JSONs (gitignored)
├── eval/           # Golden QA benchmark & RAG retrieval evaluation
├── tests/          # Unit, integration, and mocked E2E agent tests
├── .env.example    # Template for environment variables
└── requirements.txt
```

## RAG Pipeline & Retrieval Evaluation

- **Endpoints**: `POST /documents/ingest`, `POST /search` (Hybrid Semantic + BM25 + RRF), `POST /ask` (Grounded Gemini 2.5 Flash Q&A with verified `[Source N]` citations & 4-layer anti-hallucination guardrails).
- **Benchmark (`eval/golden_qa_dataset.json`)**: Curated 20-question domain benchmark modeled on real BOAMP `RC`, `CCTP`, `CCAP`, and `BPU` clauses (`Hit-rate@1 = 100.0%`, `Hit-rate@3 = 100.0%`, `MRR = 1.0000` — see `eval/results.md`).
- **Re-run Evaluation**: `python -m eval.evaluate_rag`

## Autonomous Tender Qualification Agent (Claude Tool-Use)

A production-grade autonomous agent (`app/agent/`) powered by **Anthropic Claude (`claude-sonnet-4-20250514`)** that orchestrates multi-step BOAMP tender evaluation—from deadline verification and clause extraction to Go/No-Go qualification scoring.

### Registered Agent Tools (`AGENT_TOOLS_SCHEMA`)

| Tool Name | Purpose | Key Outputs |
| :--- | :--- | :--- |
| `search_tenders` | Filter BOAMP opportunities by keyword, CPV code, or department | Ranked list of matching tenders |
| `get_tender_details` | Retrieve full metadata, buyer info, budget, and DCE filenames | Normalized tender object (`found`, `tender`) |
| `extract_requirements` | Extract structured technical & administrative obligations | Mandatory requirements & source references |
| `check_deadline` | Compute remaining submission time and urgency window | `days_remaining`, urgency status |
| `analyze_tender_document` | Classify raw French DCE text (`CCTP`, `RC`) with accent normalization | `requirements`, `elimination_criteria`, `risks` |
| `score_qualification` | Evaluate company capabilities against mandatory criteria & timeline | Quantitative score & Go/No-Go recommendation |

### Production Safeguards & Observability
- **Input Guardrails (`TenderGuardrails`)**: Blocks prompt-injection patterns and out-of-domain queries before any LLM API call (`status="blocked"`, zero token cost).
- **Prompt Caching & Cost Tracking**: Applies `cache_control: {"type": "ephemeral"}` on system instructions and tool schemas, tracking exact token breakdown and `estimated_cost_usd` per run.
- **Distributed Execution Tracing**: Every run emits a unique `trace_id` (`trc-xxxxxxxx`), per-tool latency (`duration_ms`), timeout/error isolation, and a JSON-serializable audit log via `result.to_trace_dict()`.

### Usage Example

```python
from app.agent.orchestrator import TenderAgentOrchestrator

# Requires ANTHROPIC_API_KEY in environment (.env)
orchestrator = TenderAgentOrchestrator(
    model="claude-sonnet-4-20250514",
    max_iterations=6,
    tool_timeout_seconds=15.0,
    enable_prompt_caching=True,
)

result = orchestrator.run(
    "Évalue complètement le marché public 26-104520 (délais, exigences CCTP, risques et score Go/No-Go)."
)

print(f"[{result.trace_id}] Status: {result.status} | Cost: ${result.estimated_cost_usd}")
print(result.final_answer)
print(result.to_trace_dict())
```

### Example Execution Trace (`result.to_trace_dict()`)

```json
{
  "trace_id": "trc-86d148f1",
  "status": "completed",
  "iterations_used": 4,
  "total_duration_ms": 18.42,
  "tokens": {
    "input": 2150,
    "output": 340,
    "cache_creation": 1800,
    "cache_read": 5400
  },
  "estimated_cost_usd": 0.01992,
  "steps": [
    {"iteration": 1, "tool_name": "check_deadline", "status": "success", "duration_ms": 4.62},
    {"iteration": 1, "tool_name": "get_tender_details", "status": "success", "duration_ms": 0.81},
    {"iteration": 2, "tool_name": "analyze_tender_document", "status": "success", "duration_ms": 1.15},
    {"iteration": 3, "tool_name": "score_qualification", "status": "success", "duration_ms": 1.48}
  ]
}
```

### Running the Test Suite (Including Stateful Mocked Claude E2E Tests)

```bash
pytest -v
```