# Adaptive Teaching Assistant

Multi-agent teaching assistant built with FastAPI and Streamlit, featuring RAG grounding (TF-IDF retrieval with lifespan startup reload), Bloom's Taxonomy agent modes, LLM routing/fallback, and student risk analytics.

## UI Preview

![Adaptive Teaching Assistant UI](assets/ui-demo.png)

## Architecture

```mermaid
flowchart LR
    U[Streamlit UI<br/>app.py] -->|HTTP| API[FastAPI Backend<br/>backend/main.py]
    API --> RAG[RAG Engine<br/>backend/rag.py]
    API --> AG[Bloom's Agents<br/>backend/agents.py]
    API --> RK[Risk Model<br/>backend/risk.py]
    API --> RT[LLM Router & Fallback<br/>backend/llm_router.py]
    RT --> GEM[Gemini API]
    RT --> GRQ[Groq API]

