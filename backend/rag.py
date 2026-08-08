"""
Ingestion RAG : charge les documents du dossier data/ (PDF ou .txt),
les découpe en chunks, les embed avec un modèle HuggingFace local
(gratuit, pas besoin de clé API) et les stocke dans une base Chroma
persistée sur disque.

Usage:
    python rag.py            # (ré)indexe tout le contenu de data/
"""
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_DIR = Path(__file__).parent / "data"
PERSIST_DIR = Path(__file__).parent / "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents():
    docs = []
    for path in DATA_DIR.glob("**/*"):
        if path.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif path.suffix.lower() in (".txt", ".md"):
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    return docs


def build_vectorstore():
    docs = load_documents()
    if not docs:
        raise SystemExit(
            f"Aucun document trouvé dans {DATA_DIR}. "
            "Mets des PDF/txt/md dedans (ex: tes notes de cours) avant de lancer l'ingestion."
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    print(f"{len(docs)} document(s) chargé(s) -> {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(PERSIST_DIR),
    )
    vectordb.persist()
    print(f"Index Chroma sauvegardé dans {PERSIST_DIR}")
    return vectordb


def get_vectorstore():
    """Recharge un index déjà construit (utilisé par l'agent)."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(persist_directory=str(PERSIST_DIR), embedding_function=embeddings)


if __name__ == "__main__":
    build_vectorstore()
