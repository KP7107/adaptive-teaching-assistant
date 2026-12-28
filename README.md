# Adaptive Teaching Assistant

Multi-agent teaching assistant built with FastAPI and Streamlit, featuring RAG grounding (TF-IDF retrieval with lifespan startup reload), Bloom's Taxonomy agent modes, LLM routing/fallback, and student risk analytics.

## UI Preview

![Adaptive Teaching Assistant UI](assets/ui-demo.png)

## Architecture

```mermaid
flowchart LR
    U["Streamlit UI<br/>app.py"] -->|HTTP| API["FastAPI Backend<br/>backend/main.py"]
    API --> RAG["RAG Engine<br/>backend/rag.py"]
    API --> AG["Bloom's Agents<br/>backend/agents.py"]
    API --> RK["Risk Model<br/>backend/risk.py"]
    AG --> RT["LLM Router & Fallback<br/>backend/llm_router.py"]
    RT --> GEM[Gemini API]
    RT --> GRQ[Groq API]
```

## Project structure

| File | Purpose |
| --- | --- |
| `backend/main.py` | FastAPI endpoints and startup loading of uploaded PDFs |
| `backend/rag.py` | PDF text chunking and TF-IDF retrieval |
| `backend/agents.py` | Teaching modes and Bloom's Taxonomy guidance |
| `backend/risk.py` | Logistic regression risk estimates and Bloom level recommendations |
| `backend/llm_router.py` | Gemini generation with Groq fallback |
| `backend/config.py` | Environment configuration and model defaults |
| `app.py` | Streamlit interface |
| `assets/ui-demo.png` | Interface preview |

## Setup on macOS

Use Python 3.10 or newer. From the repository directory, create and activate a virtual environment and install the dependencies.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
~~~

Edit `.env` and replace the example values with your Gemini and Groq API keys and valid model IDs for each provider. The primary model uses Gemini and the fallback model uses Groq. You can also remove the model entries to use the defaults in `backend/config.py`.

## Run locally

Start the backend from the repository directory.

~~~bash
source .venv/bin/activate
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
~~~

In a second terminal, start the interface from the same directory.

~~~bash
source .venv/bin/activate
python -m streamlit run app.py
~~~

Open the Streamlit address printed in the terminal. The interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Use Ctrl+C in each terminal to stop the services.

## Using the assistant

1. Upload course PDFs in the sidebar and select **Ingest PDFs**.
2. Optionally enter student signals and select **Assess Risk** for a recommended Bloom level.
3. Choose Explain, Solve, Quiz, or IdeaGen and a Bloom level.
4. Enter a question and select **Generate**. Expand the retrieved citations to see the source pages.

Uploaded PDFs are stored in `data/uploads` and indexed again when the backend starts.

## API endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Returns service status and the number of indexed chunks |
| POST | `/ingest` | Accepts one or more PDF files in the multipart field `files` |
| POST | `/ask` | Generates a teaching response with optional PDF citations |
| POST | `/risk` | Estimates a risk tier and recommends a Bloom level |

Example requests

~~~bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/ingest \
  -F 'files=@lecture.pdf'

curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"topic":"Explain photosynthesis","mode":"explain","bloom_level":"understand","top_k":4,"use_rag":true}'

curl -X POST http://127.0.0.1:8000/risk \
  -H 'Content-Type: application/json' \
  -d '{"attendance_rate":0.85,"quiz_avg":78,"assignment_completion":0.9,"missed_sessions":1}'
~~~

The `/ask` modes are `explain`, `solve`, `quiz`, and `ideagen`. Bloom levels are `remember`, `understand`, `apply`, `analyze`, `evaluate`, and `create`. Generation requires a configured provider. The router tries Groq if the Gemini request fails.

## Limitations

Risk estimates use a small illustrative training dataset and are intended for demonstration. Validate the model with representative learner data before using it for decisions. PDF retrieval uses extracted text, so scanned pages may require OCR before ingestion.

