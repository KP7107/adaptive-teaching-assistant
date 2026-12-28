# Changelog

## Unreleased

### Added

- FastAPI endpoints for health, PDF ingestion, teaching responses, and student risk estimates.
- Streamlit interface with course uploads, student signals, teaching modes, session history, and citations.
- TF-IDF retrieval over PDF text, with uploaded files indexed again on startup.
- Teaching modes for explanations, solutions, quizzes, and idea generation using Bloom's Taxonomy guidance.
- Gemini generation with a Groq fallback.
- Logistic regression risk estimates and Bloom level recommendations.
- README architecture diagram, UI preview, macOS setup instructions, API examples, demo walkthrough, and troubleshooting guidance.

### Limitations

- The risk model uses a small illustrative training dataset and needs validation before use for learner decisions.
- PDF retrieval depends on extractable text. Scanned pages may need OCR.
