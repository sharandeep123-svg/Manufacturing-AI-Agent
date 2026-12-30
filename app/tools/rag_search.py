
import re

from app.rag.vector_store import get_or_create_vector_store


# ============================================================
# 1. AVAILABLE SOP DOCUMENTS
# ============================================================

AVAILABLE_SOPS = {
    "cnc_overheating.txt",
    "cnc_vibration.txt",
    "preventive_maintenance.txt",
}


# ============================================================
# 2. DETECT EXPLICIT SOP DOCUMENT REQUESTS
# ============================================================

def detect_sop_source(query: str) -> str | None:
    """
    Detect whether the user explicitly mentions an SOP filename.

    Returns:
        Exact SOP filename if mentioned.
        None if no specific SOP is requested.
    """

    if not isinstance(query, str) or not query.strip():
        return None

    normalized_query = query.lower()

    for source in sorted(AVAILABLE_SOPS):

        pattern = (
            r"(?<![a-z0-9_.-])"
            + re.escape(source.lower())
            + r"(?![a-z0-9_.-])"
        )

        if re.search(pattern, normalized_query):
            return source

    return None


# ============================================================
# 3. SEARCH MAINTENANCE SOP DOCUMENTS
# ============================================================

def search_maintenance_sops(
    query: str,
    k: int = 3,
    source: str = None,
) -> dict:
    """
    Search maintenance SOP documents using FAISS.

    Features:

    1. Searches across all SOP documents by default.
    2. Automatically detects explicitly mentioned SOP filenames.
    3. Supports manual source filtering.
    4. Prevents unrelated SOP results when a source is selected.
    5. Returns source metadata with every retrieved chunk.
    """

    # --------------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------------

    if not isinstance(query, str) or not query.strip():

        return {
            "status": "error",
            "message": "Search query cannot be empty.",
            "results": [],
        }

    if not isinstance(k, int) or isinstance(k, bool) or k < 1:

        return {
            "status": "error",
            "message": "k must be a positive integer.",
            "results": [],
        }

    query = query.strip()

    # --------------------------------------------------------
    # SOURCE DETECTION
    # --------------------------------------------------------

    detected_source = detect_sop_source(query)

    # Explicit source argument takes precedence.
    if source is not None:

        if not isinstance(source, str) or source not in AVAILABLE_SOPS:

            return {
                "status": "error",
                "message": (
                    f"Unknown SOP source: {source}. "
                    f"Available sources: "
                    f"{', '.join(sorted(AVAILABLE_SOPS))}"
                ),
                "results": [],
            }

    elif detected_source is not None:

        source = detected_source

    # --------------------------------------------------------
    # VECTOR STORE RETRIEVAL
    # --------------------------------------------------------

    try:

        vector_store = get_or_create_vector_store()

        total_documents = vector_store.index.ntotal

        if total_documents == 0:

            return {
                "status": "error",
                "message": "The FAISS vector store is empty.",
                "results": [],
            }

        # ----------------------------------------------------
        # BUILD SEARCH OPTIONS
        # ----------------------------------------------------

        search_options = {}

        if source is not None:

            # Restrict search to the requested SOP.
            search_options["filter"] = {
                "source": source
            }

            # Retrieve enough candidates for metadata filtering.
            search_options["fetch_k"] = max(
                total_documents,
                k
            )

        # ----------------------------------------------------
        # PERFORM SIMILARITY SEARCH
        # ----------------------------------------------------

        documents = vector_store.similarity_search(
            query,
            k=min(k, total_documents),
            **search_options,
        )

        # ----------------------------------------------------
        # VALIDATE AND FORMAT RESULTS
        # ----------------------------------------------------

        formatted_results = []

        for document in documents:

            document_source = document.metadata.get(
                "source"
            )

            # Reject documents without valid source metadata.
            if document_source not in AVAILABLE_SOPS:
                continue

            # Strict source filtering.
            if source is not None:

                if document_source != source:
                    continue

            content = document.page_content

            if not isinstance(content, str) or not content.strip():
                continue

            formatted_results.append({
                "source": document_source,
                "content": content.strip(),
            })

        # ----------------------------------------------------
        # NO RESULTS
        # ----------------------------------------------------

        if not formatted_results:

            if source is not None:

                return {
                    "status": "success",
                    "query": query,
                    "requested_source": source,
                    "result_count": 0,
                    "results": [],
                    "message": (
                        f"No relevant content was found in {source}. "
                        "No other SOP documents were used."
                    ),
                }

            return {
                "status": "success",
                "query": query,
                "requested_source": None,
                "result_count": 0,
                "results": [],
                "message": (
                    "No relevant maintenance SOP information "
                    "was found."
                ),
            }

        # ----------------------------------------------------
        # SUCCESSFUL SEARCH RESPONSE
        # ----------------------------------------------------

        return {
            "status": "success",
            "query": query,
            "requested_source": source,
            "result_count": len(formatted_results),
            "results": formatted_results,
        }

    except Exception as error:

        return {
            "status": "error",
            "message": f"SOP search failed: {error}",
            "results": [],
        }


# ============================================================
# 4. FORMAT SEARCH RESULTS
# ============================================================

def format_search_results(search_result: dict) -> str:
    """
    Convert retrieved SOP documents into readable context.

    Only retrieved document content is included.
    """

    if not isinstance(search_result, dict):

        return "Invalid SOP search result."

    if search_result.get("status") != "success":

        return search_result.get(
            "message",
            "SOP search failed."
        )

    results = search_result.get("results", [])

    if not results:

        return search_result.get(
            "message",
            "No relevant maintenance SOP information found."
        )

    requested_source = search_result.get(
        "requested_source"
    )

    output = []

    output.append(
        "MAINTENANCE SOP REFERENCE CONTEXT"
    )

    if requested_source:

        output.append(
            f"STRICT SOURCE RESTRICTION: {requested_source}"
        )

        output.append(
            "Use only the following requested SOP document. "
            "Do not introduce information from other SOP files."
        )

    else:

        output.append(
            "Multiple SOP documents may be used when relevant."
        )

    for index, result in enumerate(results, start=1):

        document_source = result.get(
            "source",
            "Unknown source"
        )

        content = result.get(
            "content",
            ""
        )

        # Additional formatting-level source protection.
        if (
            requested_source is not None
            and document_source != requested_source
        ):
            continue

        if not content.strip():
            continue

        output.append(
            f"\nSOURCE {index}: {document_source}\n"
            f"DOCUMENT CONTENT:\n{content}"
        )

    return "\n\n".join(output)
