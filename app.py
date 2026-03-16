from __future__ import annotations

import os
import tempfile
from typing import List

from fastapi import FastAPI, File, Form, UploadFile
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import whisper
except Exception:  # pragma: no cover
    whisper = None

app = FastAPI(title="Video Transcription Search", version="1.0.0")


class SearchResponse(BaseModel):
    transcript_preview: str
    query: str
    relevance_score: float


def transcribe_file(path: str) -> str:
    if whisper is None:
        return (
            "Whisper is not installed in the current environment. "
            "Install dependencies and ffmpeg to enable full transcription."
        )
    model = whisper.load_model("base")
    result = model.transcribe(path)
    return result["text"]


def score_query(transcript: str, query: str) -> float:
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([transcript, query])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])


@app.get("/")
def root() -> dict:
    return {"message": "Video transcription and search API is running."}


@app.post("/transcribe-search", response_model=SearchResponse)
async def transcribe_and_search(file: UploadFile = File(...), query: str = Form(...)) -> SearchResponse:
    suffix = os.path.splitext(file.filename or "uploaded.mp4")[-1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    transcript = transcribe_file(tmp_path)
    score = score_query(transcript, query)
    return SearchResponse(
        transcript_preview=transcript[:900],
        query=query,
        relevance_score=round(score, 4),
    )
