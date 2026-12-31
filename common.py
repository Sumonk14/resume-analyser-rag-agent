import os
import tempfile
import unicodedata
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")


def normalize_text(text: str) -> str:
    """Normalize styled Unicode characters (e.g. LinkedIn bold text) into plain ASCII/Unicode."""
    return unicodedata.normalize("NFKC", text).strip()


def _require_api_key() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add it to resume/.env as GOOGLE_API_KEY=your_key."
        )


def get_llm(model: str | None = None) -> ChatGoogleGenerativeAI:
    """Return the configured Gemini chat model."""
    _require_api_key()
    return ChatGoogleGenerativeAI(
        model=model or DEFAULT_CHAT_MODEL,
        temperature=0,
    )


def get_embeddings(model: str | None = None) -> GoogleGenerativeAIEmbeddings:
    """Return the configured Gemini embedding model."""
    _require_api_key()
    return GoogleGenerativeAIEmbeddings(
        model=model or DEFAULT_EMBEDDING_MODEL,
    )


def load_resume_documents(uploaded_file) -> list[Document]:
    """Load an uploaded PDF or TXT resume using LangChain document loaders."""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ValueError(f"Unsupported file type: {suffix}. Upload a PDF or TXT file.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
        else:
            loader = TextLoader(tmp_path, encoding="utf-8")
        return loader.load()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def make_store(documents: list[Document] | str) -> Chroma:
    """Split resume content into chunks and index them in an ephemeral ChromaDB store."""
    if isinstance(documents, str):
        docs = [Document(page_content=normalize_text(documents))]
    else:
        docs = [
            Document(page_content=normalize_text(doc.page_content), metadata=doc.metadata)
            for doc in documents
        ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", "•", "- ", ". ", " "],
    )
    chunks = [chunk for chunk in splitter.split_documents(docs) if chunk.page_content.strip()]
    if not chunks:
        raise ValueError("No readable text found in the uploaded resume.")

    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=f"resume_{uuid4().hex}",
    )
