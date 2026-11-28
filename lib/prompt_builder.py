def format_context_chunk(chunk):
    """Format one retrieved chunk for the prompt context block."""
    source_id = chunk.get("source_id", "")
    title = chunk.get("title", "")
    category = chunk.get("category", "")
    section = chunk.get("section", "")
    text = chunk.get("text", "")
    return (
        f"Source ID: {source_id}\n"
        f"Title: {title}\n"
        f"Category: {category}\n"
        f"Section: {section}\n"
        f"Text: {text}"
    )


def build_rag_prompt(question, context_chunks):
    """Build a structured RAG prompt from a question and retrieved context."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be blank.")

    usable_chunks = []
    for chunk in context_chunks or []:
        if not isinstance(chunk, dict):
            continue
        text = chunk.get("text", "")
        if isinstance(text, str) and text.strip():
            usable_chunks.append(chunk)

    if not usable_chunks:
        raise ValueError("Context must contain usable text.")

    context_block = "\n\n".join(
        format_context_chunk(chunk) for chunk in usable_chunks
    )

    return (
        "Instructions:\n"
        "Use only the approved context to answer the question. "
        "Do not invent unsupported details. "
        "If the approved context is incomplete, identify the missing information. "
        "Answer concisely and use source IDs when helpful.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question:\n{question.strip()}\n\n"
        "Response Requirements:\n"
        "- Use only the approved context.\n"
        "- Do not invent details that are not supported by the approved context.\n"
        "- Identify missing information when the context is incomplete.\n"
        "- Answer concisely.\n"
        "- Use source IDs when helpful.\n"
    )
