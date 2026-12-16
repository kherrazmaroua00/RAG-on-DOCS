def chunk_documents(
    documents: list[dict],
    chunk_size: int = 500,
    overlap: int = 100
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks = []

    for document in documents:

        text = document["text"]
        metadata = document["metadata"]

        start = 0
        chunk_index = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            # don't cut a word at the end (space or line break)
            if end < len(text):
                space = max(
                    text.rfind(" ", start, end),
                    text.rfind("\n", start, end)
                )
                if space > start + overlap:
                    end = space

            chunks.append({
                "text": text[start:end],
                "metadata": {
                    **metadata,
                    "chunk_index": chunk_index,
                    "start_char": start,
                    "end_char": end
                }
            })

            # stop at the end of the page (no tiny duplicate)
            if end == len(text):
                break

            chunk_index += 1
            start = end - overlap

            # don't start in the middle of a word
            while start < end and not text[start - 1].isspace():
                start += 1

    return chunks