import re
import time
from google import genai
from groq import Groq

from . import config
from .schemas import AgentName

_gemini_client: genai.Client | None = None
_groq_client: Groq | None = None


def _get_gemini_client() -> genai.Client:
    global _gemini_client
    if _gemini_client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        _gemini_client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _gemini_client


def _get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set in .env")
        _groq_client = Groq(api_key=config.GROQ_API_KEY)
    return _groq_client


def select_agent(question: str, preferred: AgentName | None = None) -> AgentName:
    if preferred:
        return preferred
    q = question.lower()
    if any(k in q for k in ["quiz", "mcq", "test me", "flashcard", "practice questions"]):
        return "Quiz"
    if any(k in q for k in ["solve", "calculate", "derive", "step-by-step", "debug", "find x"]):
        return "Solve"
    if any(k in q for k in ["idea", "project", "brainstorm", "topic", "use case", "extension"]):
        return "IdeaGen"
    return "Explain"


def _call_gemini(prompt: str, model: str) -> str:
    client = _get_gemini_client()
    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()


def _call_groq(prompt: str, model: str) -> str:
    client = _get_groq_client()
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return (completion.choices[0].message.content or "").strip()


def generate_with_fallback(prompt: str) -> tuple[str, str, bool, float]:
    """Returns (answer, model_used, fallback_triggered, latency_ms)."""
    primary = config.PRIMARY_MODEL
    fallback = config.FALLBACK_MODEL
    start = time.perf_counter()

    try:
        answer = _call_gemini(prompt, primary)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return answer, primary, False, latency_ms
    except Exception as primary_err:
        try:
            answer = _call_groq(prompt, fallback)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return answer, fallback, True, latency_ms
        except Exception as fallback_err:
            raise RuntimeError(
                f"Both primary ({primary}: {primary_err}) and fallback ({fallback}: {fallback_err}) failed."
            ) from fallback_err


def estimate_grounding(answer: str, context_chunks: list[str]) -> tuple[float, float]:
    """Returns (grounding_score, hallucination_risk) in [0.0, 1.0]."""
    if not context_chunks:
        return 0.0, 1.0
    ctx_tokens = set(re.findall(r"[a-zA-Z]{4,}", " ".join(context_chunks).lower()))
    ans_tokens = set(re.findall(r"[a-zA-Z]{4,}", answer.lower()))
    if not ans_tokens:
        return 0.5, 0.5
    overlap = len(ans_tokens & ctx_tokens) / len(ans_tokens)
    grounding = round(min(1.0, overlap * 1.4), 2)
    hallucination_risk = round(max(0.0, 1.0 - grounding), 2)
    return grounding, hallucination_risk
