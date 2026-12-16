from src.vector_store.faiss_store import load_store
from src.retrieval.retriever import retrieve

index, chunks = load_store()   # no need to read the PDF again

question = input("Your question: ")

for chunk, score in retrieve(question, index, chunks):
    print("\nScore:", round(score, 2), "| Page:", chunk["metadata"]["page"])
    print(chunk["text"])