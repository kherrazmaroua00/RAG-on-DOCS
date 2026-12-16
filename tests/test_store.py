from src.document_processing.pdf_loader import load_pdf
from src.chunking.text_chunker import chunk_documents
from src.embeddings.embedder import embed_chunks
from src.vector_store.faiss_store import save_store, load_store

chunks = chunk_documents(load_pdf("data/research_paper.pdf"))
embeddings = embed_chunks(chunks)

save_store(chunks, embeddings)          # save
index, loaded = load_store()            # read back

print("Vectors saved:", index.ntotal)
print("Chunks loaded:", len(loaded))