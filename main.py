from src.vector_store.faiss_store import load_store
from src.retrieval.retriever import retrieve
from src.generation.generator import generate_answer

index, chunks = load_store()

question = input("Your question: ")
results = retrieve(question, index, chunks)

print("\nAnswer:", generate_answer(question, results))