# Video Transcription Search

A FastAPI service that transcribes uploaded audio/video files and scores how relevant they are to a search query.

## What it does
- Accepts an uploaded media file
- Uses Whisper for transcription
- Uses TF-IDF similarity to evaluate relevance to a user query
- Returns a transcript preview and search score

## Why it is recruiter-friendly
This project combines speech AI, information retrieval, file upload handling, and useful product framing.

## Notes
You need ffmpeg installed locally for Whisper transcription to work.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```
