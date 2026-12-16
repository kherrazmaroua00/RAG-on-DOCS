
from src.document_processing.pdf_loader import load_pdf


documents = load_pdf("data/research_paper.pdf")

print(f"Number of extracted pages: {len(documents)}")

for document in documents[:2]:
    print("\nSource:", document["metadata"]["source"])
    print("Page:", document["metadata"]["page"])
    print("Text:", document["text"][:300])
