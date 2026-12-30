
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from app.config import (
    EMBEDDING_MODEL,
    VECTORSTORE_DIRECTORY,
)

from app.rag.document_loader import load_and_split_sops


def get_embeddings():
    """Initialize the sentence-transformer embedding model."""

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store():
    """Create FAISS vector store from maintenance SOP documents."""

    documents = load_and_split_sops()

    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        documents,
        embeddings,
    )

    save_vector_store(vector_store)

    return vector_store


def save_vector_store(vector_store):
    """Save the FAISS index locally."""

    directory = Path(VECTORSTORE_DIRECTORY)
    directory.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(str(directory))

    print(f"FAISS vector store saved at: {directory}")

def load_vector_store():
    directory = Path(VECTORSTORE_DIRECTORY)

    if not directory.exists():
        raise FileNotFoundError(
            "FAISS vector store not found. Build it first."
        )

    embeddings = get_embeddings()

    return FAISS.load_local(
        str(directory),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_or_create_vector_store():
    """Load existing index or create a new one."""

    directory = Path(VECTORSTORE_DIRECTORY)

    index_file = directory / "index.faiss"

    if index_file.exists():
        print("Loading existing FAISS vector store...")
        return load_vector_store()

    print("Building new FAISS vector store...")
    return build_vector_store()
