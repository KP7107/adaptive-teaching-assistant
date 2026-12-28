from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    source: str
    page: int
    chunk_id: int
    text: str


class RagIndex:
    def __init__(self, chunk_size: int = 700, overlap: int = 120) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def _split_text(self, text: str) -> list[str]:
        cleaned = " ".join(text.split())
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        pieces: list[str] = []
        step = max(1, self.chunk_size - self.overlap)
        start = 0
        while start < len(cleaned):
            end = start + self.chunk_size
            piece = cleaned[start:end].strip()
            if piece:
                pieces.append(piece)
            if end >= len(cleaned):
                break
            start += step
        return pieces

    def ingest_pdfs(self, pdf_paths: list[str | Path]) -> int:
        new_chunks: list[Chunk] = []
        for raw_path in pdf_paths:
            path = Path(raw_path)
            if not path.exists() or path.suffix.lower() != ".pdf":
                continue
            reader = PdfReader(str(path))
            for page_idx, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                for idx, piece in enumerate(self._split_text(text)):
                    new_chunks.append(
                        Chunk(
                            source=path.name,
                            page=page_idx,
                            chunk_id=idx,
                            text=piece,
                        )
                    )

        self.chunks = new_chunks
        if self.chunks:
            self._vectorizer = TfidfVectorizer(stop_words="english")
            self._matrix = self._vectorizer.fit_transform([c.text for c in self.chunks])
        else:
            self._vectorizer = None
            self._matrix = None
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        if not self.chunks or self._vectorizer is None or self._matrix is None:
            return []
        q_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._matrix).ravel()
        ranked_indices = scores.argsort()[::-1][:top_k]

        results: list[dict] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            chunk = self.chunks[idx]
            results.append(
                {
                    "source": chunk.source,
                    "page": chunk.page,
                    "chunk_id": chunk.chunk_id,
                    "score": round(score, 4),
                    "text": chunk.text,
                }
            )
        return results
