# Adaptive Teaching Assistant

An AI-powered teaching assistant built with **FastAPI**, **Streamlit**, **TF-IDF RAG**, multi-agent Bloom's Taxonomy prompting, and a **scikit-learn** logistic regression student risk forecaster.

## Project Structure

- `backend/main.py` — FastAPI app with `lifespan` startup RAG reload and endpoints (`/health`, `/ingest`, `/ask`, `/risk`)
- `backend/rag.py` — PDF chunking and TF-IDF retrieval
- `backend/agents.py` — Teaching modes (`explain`, `solve`, `quiz`, `ideagen`) adapted to Bloom's Taxonomy
- `backend/risk.py` — Logistic regression risk tier & recommended Bloom level
- `backend/llm_router.py` — LLM routing and fallback handling
- `app.py` — Streamlit UI with PDF ingestion, risk sidebar, session history, and citations

## Setup & Run (macOS)

1. Create and activate the virtual environment, then install dependencies:
   - `python3 -m venv .venv`
   - `source .venv/bin/activate`
   - `pip install -r requirements.txt`

2. Add your API keys to `.env` (never commit `.env`).

3. Start the backend (Tab 1):
   - `uvicorn backend.main:app --reload --port 8000`

4. Start the frontend (Tab 2):
   - `streamlit run app.py`

## API Endpoints

- `GET /health` — Service status and indexed chunk count
- `POST /ingest` — Upload and index course PDFs
- `POST /ask` — Generate a mode- and Bloom-adapted response with optional RAG citations
- `POST /risk` — Predict student risk tier and recommended Bloom level
