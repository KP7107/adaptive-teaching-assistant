from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.agents import Mode, run_agent
from backend.rag import RagIndex
from backend.risk import RiskForecaster, StudentSignals

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

rag_index = RagIndex()
risk_forecaster = RiskForecaster()


@asynccontextmanager
async def lifespan(_: FastAPI):
    existing = sorted(UPLOAD_DIR.glob("*.pdf"))
    if existing:
        rag_index.ingest_pdfs(existing)
    yield


app = FastAPI(
    title="Adaptive Teaching Assistant API",
    version="0.1.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    mode: Mode = "explain"
    bloom_level: str = "understand"
    top_k: int = Field(default=4, ge=1, le=10)
    use_rag: bool = True


class RiskRequest(BaseModel):
    attendance_rate: float = Field(..., ge=0.0, le=1.0)
    quiz_avg: float = Field(..., ge=0.0, le=100.0)
    assignment_completion: float = Field(..., ge=0.0, le=1.0)
    missed_sessions: int = Field(..., ge=0)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "indexed_chunks": len(rag_index.chunks),
    }


@app.post("/ingest")
async def ingest_pdfs(files: list[UploadFile] = File(...)) -> dict:
    saved_paths: list[Path] = []
    for file in files:
        filename = Path(file.filename or "").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Only PDF files are supported: {filename}",
            )
        dest = UPLOAD_DIR / filename
        content = await file.read()
        dest.write_bytes(content)
        saved_paths.append(dest)

    existing = sorted(UPLOAD_DIR.glob("*.pdf"))
    total_chunks = rag_index.ingest_pdfs(existing)
    return {
        "uploaded_files": [p.name for p in saved_paths],
        "total_indexed_chunks": total_chunks,
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    chunks = rag_index.retrieve(req.topic, top_k=req.top_k) if req.use_rag else []
    try:
        return run_agent(
            mode=req.mode,
            topic=req.topic,
            bloom_level=req.bloom_level,
            chunks=chunks,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/risk")
def predict_risk(req: RiskRequest) -> dict:
    return risk_forecaster.predict(
        StudentSignals(
            attendance_rate=req.attendance_rate,
            quiz_avg=req.quiz_avg,
            assignment_completion=req.assignment_completion,
            missed_sessions=req.missed_sessions,
        )
    )
