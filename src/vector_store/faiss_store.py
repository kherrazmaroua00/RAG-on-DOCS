import json
from pathlib import Path
import faiss


def save_store(chunks, embeddings, folder="storage"):
    Path(folder).mkdir(exist_ok=True)

    index = faiss.IndexFlatIP(embeddings.shape[1])  # empty box for 384 numbers
    index.add(embeddings)                           # put the numbers in

    faiss.write_index(index, f"{folder}/index.faiss")  # save numbers

    with open(f"{folder}/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f)                           # save text


def load_store(folder="storage"):
    index = faiss.read_index(f"{folder}/index.faiss")

    with open(f"{folder}/chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    return index, chunks