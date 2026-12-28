import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "openai/gpt-oss-20b")

CHUNK_SIZE = 600
CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 4

BLOOM_PROMPTS: dict[str, str] = {
    "Remember": "Focus on key definitions, facts, terms, and direct recall.",
    "Understand": "Explain concepts clearly in plain language with analogies and examples.",
    "Apply": "Show how to use the concept on a concrete problem or scenario.",
    "Analyze": "Break down relationships, assumptions, causes, and trade-offs.",
    "Evaluate": "Critique approaches, compare evidence, and justify judgments.",
    "Create": "Synthesize concepts into new designs, plans, or original solutions.",
}
