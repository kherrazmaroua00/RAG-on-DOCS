from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(chunks: list[dict]):
    texts = [chunk["text"] for chunk in chunks]

    return model.encode(texts, normalize_embeddings=True)