
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import (
    SOP_DIRECTORY,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def load_sop_documents():
    """Load all text-based maintenance SOP documents."""

    directory = Path(SOP_DIRECTORY)

    if not directory.exists():
        raise FileNotFoundError(
            f"SOP directory not found: {directory}"
        )

    documents = []

    for file_path in directory.glob("*.txt"):
        try:
            content = file_path.read_text(encoding="utf-8")

            if not content.strip():
                continue

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": file_path.name,
                        "document_type": "maintenance_sop",
                    },
                )
            )

        except UnicodeDecodeError as error:
            raise ValueError(
                f"Could not read {file_path.name} as UTF-8"
            ) from error

    if not documents:
        raise ValueError(
            f"No readable SOP text files found in {directory}"
        )

    return documents


def split_sop_documents(documents):
    """Split SOP documents into smaller searchable chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    return chunks


def load_and_split_sops():
    """Load SOP documents and return their chunks."""

    documents = load_sop_documents()

    chunks = split_sop_documents(documents)

    print(f"Loaded SOP documents: {len(documents)}")
    print(f"Created document chunks: {len(chunks)}")

    return chunks
