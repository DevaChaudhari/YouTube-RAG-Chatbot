"""HTTP API for the YouTube RAG chatbot. Serves the static page in web/.

Run locally: uvicorn api:app --reload
"""
import os

import requests
from dotenv import load_dotenv

for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(proxy_var, None)

load_dotenv(override=True)
os.environ["GOOGLE_API_KEY"] = (os.getenv("GOOGLE_API_KEY") or "").strip().strip('"').strip("'")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from youtube_transcript_api import (
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    TranscriptsDisabled,
)

from rag_pipeline import InvalidVideoUrl, answer_question

app = FastAPI(title="YouTube RAG Chatbot")

ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    video_url: str = Field(..., min_length=1, max_length=300)
    question: str = Field(..., min_length=1, max_length=1000)


class AskResponse(BaseModel):
    answer: str
    video_id: str
    title: str
    channel: str


@app.get("/health")
def health():
    return {"status": "ok", "gemini_key_loaded": bool(os.environ["GOOGLE_API_KEY"])}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not os.environ["GOOGLE_API_KEY"]:
        raise HTTPException(status_code=500, detail="GOOGLE_API_KEY is not set on the server.")
    try:
        return answer_question(req.video_url, req.question.strip())
    except InvalidVideoUrl as e:
        raise HTTPException(status_code=400, detail=str(e))
    except TranscriptsDisabled:
        raise HTTPException(status_code=422, detail="No captions available for this video.")
    except NoTranscriptFound:
        raise HTTPException(status_code=422, detail="No supported transcript found for this video.")
    except CouldNotRetrieveTranscript as e:
        # Includes YouTube blocking the server's IP address.
        reason = type(e).__name__
        raise HTTPException(status_code=502, detail=f"YouTube did not return a transcript ({reason}).")
    except requests.HTTPError:
        raise HTTPException(status_code=404, detail="Could not find that YouTube video. Check the URL.")
    except Exception as e:
        message = str(e)
        if "API key expired" in message or "API_KEY_INVALID" in message:
            message = "The server's Gemini API key was rejected."
        raise HTTPException(status_code=502, detail=f"Could not answer: {message[:300]}")
