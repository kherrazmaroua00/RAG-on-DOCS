from src.document_processing.pdf_loader import load_pdf
from src.chunking.text_chunker import chunk_documents
from src.embeddings.embedder import embed_chunks

documents = load_pdf("data/research_paper.pdf")
chunks = chunk_documents(documents)
embeddings = embed_chunks(chunks)

print("Chunks:", len(chunks))
print("Embeddings shape:", embeddings.shape)
print("First 5 numbers:", embeddings[0][:5])