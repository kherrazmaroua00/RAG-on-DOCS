
from src.document_processing.pdf_loader import load_pdf
from src.chunking.text_chunker import chunk_documents


documents = load_pdf("data/research_paper.pdf")

chunks = chunk_documents(
    documents,
    chunk_size=500,
    overlap=100
)

print("Original pages:", len(documents))
print("Generated chunks:", len(chunks))

for chunk in chunks[:3]:

    print("\nChunk:", chunk["metadata"]["chunk_index"])
    print("Page:", chunk["metadata"]["page"])
    print("Text:", chunk["text"][:150])
