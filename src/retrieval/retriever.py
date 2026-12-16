from src.embeddings.embedder import model


def retrieve(question, index, chunks, k=5):
    query = model.encode([question], normalize_embeddings=True)

    scores, ids = index.search(query, k)

    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]