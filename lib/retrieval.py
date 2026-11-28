CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "customer_success_knowledge"
DEFAULT_TOP_K = 3


def get_chroma_collection(path=CHROMA_PATH, collection_name=COLLECTION_NAME):
    """Return a persistent Chroma collection for manual local testing."""
    import chromadb

    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(collection_name)


def _first_result_list(value):
    """Unwrap Chroma's extra list layer, for example [["chunk-1"]]."""
    if isinstance(value, list) and value and isinstance(value[0], list):
        return value[0]
    if isinstance(value, list):
        return value
    return []


def format_chroma_results(results):
    """Normalize Chroma query results into context chunk dictionaries.

    Chroma query results often look like:
        {
            "ids": [["chunk-1"]],
            "documents": [["Text"]],
            "metadatas": [[{"source_id": "SRC-1"}]],
            "distances": [[0.12]]
        }
    """
    if not isinstance(results, dict):
        return []

    documents = _first_result_list(results.get("documents"))
    ids = _first_result_list(results.get("ids"))
    metadatas = _first_result_list(results.get("metadatas"))
    distances = _first_result_list(results.get("distances"))

    chunks = []
    for index, document in enumerate(documents):
        if not isinstance(document, str) or not document.strip():
            continue

        metadata = {}
        if index < len(metadatas) and isinstance(metadatas[index], dict):
            metadata = metadatas[index]

        chunk_id = ids[index] if index < len(ids) else ""
        distance = distances[index] if index < len(distances) else None

        chunks.append(
            {
                "id": chunk_id,
                "text": document.strip(),
                "source_id": metadata.get("source_id", ""),
                "title": metadata.get("title", ""),
                "category": metadata.get("category", ""),
                "section": metadata.get("section", ""),
                "distance": distance,
            }
        )

    return chunks


def retrieve_context(question, collection=None, top_k=DEFAULT_TOP_K):
    """Retrieve context chunks for a user question.

    Tests may pass a fake collection. Manual use should call Chroma.
    """
    if not isinstance(question, str) or not question.strip():
        return []

    if collection is None:
        collection = get_chroma_collection()

    results = collection.query(
        query_texts=[question.strip()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return format_chroma_results(results)
