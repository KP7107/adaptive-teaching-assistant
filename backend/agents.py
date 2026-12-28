from typing import Literal
from backend.llm_router import generate_with_fallback

Mode = Literal["explain", "solve", "quiz", "ideagen"]

BLOOM_GUIDANCE = {
    "remember": "Focus on key definitions, facts, and recall checks.",
    "understand": "Explain concepts in plain language with analogies and examples.",
    "apply": "Show step-by-step usage on concrete scenarios or problems.",
    "analyze": "Break down relationships, compare trade-offs, and identify edge cases.",
    "evaluate": "Critique approaches, justify choices, and weigh evidence.",
    "create": "Synthesize new designs, extensions, or original artifacts.",
}

MODE_INSTRUCTIONS = {
    "explain": "Give a clear, structured explanation. Include a short summary and cite PDF sources as [source, p.X] when context is provided.",
    "solve": "Provide a step-by-step solution. Show the reasoning before the final answer, and note common mistakes.",
    "quiz": "Create a practice quiz (mix of multiple-choice and short-answer questions) with an answer key and brief explanations.",
    "ideagen": "Generate practical teaching ideas, activities, analogies, and project prompts tailored to the topic.",
}


def format_context(chunks: list[dict]) -> str:
    if not chunks:
        return "No uploaded PDF context matched this query."
    formatted = []
    for c in chunks:
        formatted.append(
            f"[{c['source']}, p.{c['page']} | score={c['score']}]\n{c['text']}"
        )
    return "\n\n".join(formatted)


def run_agent(
    mode: Mode,
    topic: str,
    bloom_level: str = "understand",
    chunks: list[dict] | None = None,
) -> dict:
    bloom_key = bloom_level.strip().lower()
    bloom_note = BLOOM_GUIDANCE.get(bloom_key, BLOOM_GUIDANCE["understand"])
    mode_note = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["explain"])
    context_block = format_context(chunks or [])

    prompt = f"""You are an adaptive teaching assistant.
Mode: {mode.upper()}
Instruction: {mode_note}
Bloom's Taxonomy Level: {bloom_key.title()} — {bloom_note}

Reference Context:
{context_block}

User Request:
{topic}
"""
    answer, model_used, fallback_used, latency_ms = generate_with_fallback(prompt)
    return {
        "mode": mode,
        "bloom_level": bloom_key,
        "answer": answer,
        "model": model_used,
        "fallback_used": fallback_used,
        "latency_ms": latency_ms,
        "citations": [
            {"source": c["source"], "page": c["page"], "score": c["score"]}
            for c in (chunks or [])
        ],
    }
