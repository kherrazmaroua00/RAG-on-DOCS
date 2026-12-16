
from pathlib import Path
from pypdf import PdfReader


def load_pdf(file_path: str) -> list[dict]:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    reader = PdfReader(str(path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if not text.strip():
            continue

        document = {
            "text": text,
            "metadata": {
                "source": path.name,
                "page": page_number
            }
        }

        documents.append(document)

    return documents
