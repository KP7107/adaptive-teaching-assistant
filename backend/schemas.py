from typing import Literal
from pydantic import BaseModel, Field

AgentName = Literal["Explain", "Solve", "Quiz", "IdeaGen"]
BloomLevel = Literal[
    "Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"
]
RiskTier = Literal["Low", "Medium", "High"]

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    bloom_level: BloomLevel = "Understand"
    preferred_agent: AgentName | None = None
    top_k: int = Field(default=4, ge=1, le=10)

class TelemetryMetrics(BaseModel):
    model_used: str
    fallback_triggered: bool
    latency_ms: float = Field(..., ge=0.0)
    grounding_score: float = Field(..., ge=0.0, le=1.0)
    hallucination_risk: float = Field(..., ge=0.0, le=1.0)

class QueryResponse(BaseModel):
    agent: AgentName
    bloom_level: BloomLevel
    answer: str
    sources: list[str]
    metrics: TelemetryMetrics

class StudentMetricsInput(BaseModel):
    attendance_pct: float = Field(..., ge=0, le=100)
    avg_quiz_score: float = Field(..., ge=0, le=100)
    assignment_completion_pct: float = Field(..., ge=0, le=100)
    study_hours_per_week: float = Field(..., ge=0, le=100)

class RiskPredictionResponse(BaseModel):
    predicted_score: float
    risk_tier: RiskTier
    recommended_bloom_level: BloomLevel
