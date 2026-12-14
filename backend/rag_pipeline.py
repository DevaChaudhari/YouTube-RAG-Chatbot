"""YouTube transcript RAG pipeline used by the web API (api.py).

Same steps as the Streamlit app in app.py: fetch video metadata and transcript, split,
embed with Gemini into a FAISS index, retrieve, answer with Gemini.
"""
import os
import re
from functools import lru_cache

import requests
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import YouTubeTranscriptApi

EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
TRANSCRIPT_LANGUAGES = ["en", "en-US", "en-IN", "hi"]

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
URL_PATTERNS = [
    r"(?:v=)([^&]+)",
    r"youtu\.be/([^?&]+)",
    r"youtube\.com/embed/([^?&]+)",
    r"youtube\.com/shorts/([^?&]+)",
]

PROMPT = PromptTemplate(
    template="""
You are a helpful assistant.
Answer ONLY from the provided video metadata and transcript context.
If the context is insufficient, say "I don't know".
Always answer in the same language as the question. If the question is in
English, answer in English, even when the transcript is in another language.
You may translate facts from the context into the question's language.

Context:
{context}

Question:
{question}
""",
    input_variables=["context", "question"],
)


class InvalidVideoUrl(ValueError):
    pass


def get_video_id(video_url: str) -> str:
    """Return the 11-character video ID from a YouTube URL (or a bare ID)."""
    video_id = video_url.strip()
    for pattern in URL_PATTERNS:
        match = re.search(pattern, video_url)
        if match:
            video_id = match.group(1)
            break
    if not VIDEO_ID_RE.match(video_id):
        raise InvalidVideoUrl("That does not look like a YouTube video URL.")
    return video_id


def _session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def get_video_metadata(video_id: str) -> dict:
    response = _session().get(
        "https://www.youtube.com/oembed",
        params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    return {
        "title": data.get("title", "Unknown"),
        "channel": data.get("author_name", "Unknown"),
        "channel_url": data.get("author_url", "Unknown"),
    }


def get_transcript(video_id: str) -> str:
    api = YouTubeTranscriptApi(http_client=_session())
    transcript = api.fetch(video_id, languages=TRANSCRIPT_LANGUAGES)
    return " ".join(chunk.text for chunk in transcript)


# A warm server keeps the last few videos indexed, so follow-up questions skip the
# transcript fetch and the embedding calls.
@lru_cache(maxsize=4)
def _load_video(video_id: str):
    metadata = get_video_metadata(video_id)
    transcript = get_transcript(video_id)
    metadata_text = "\n".join(
        [
            f"Video title: {metadata['title']}",
            f"YouTuber/channel name: {metadata['channel']}",
            f"Channel URL: {metadata['channel_url']}",
        ]
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.create_documents([metadata_text, transcript])
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    return metadata, FAISS.from_documents(chunks, embeddings)


def _format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def answer_question(video_url: str, question: str) -> dict:
    video_id = get_video_id(video_url)
    metadata, vector_store = _load_video(video_id)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    chain = (
        RunnableParallel(
            {"context": retriever | RunnableLambda(_format_docs), "question": RunnablePassthrough()}
        )
        | PROMPT
        | ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)
        | StrOutputParser()
    )
    return {
        "answer": chain.invoke(question),
        "video_id": video_id,
        "title": metadata["title"],
        "channel": metadata["channel"],
    }
