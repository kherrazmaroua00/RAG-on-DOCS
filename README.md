# My RAG Engine

Ask questions about a PDF and get answers with page numbers.

## How it works
PDF → chunks → embeddings → FAISS → retrieval → answer (Groq)

## Setup
```bash
pip install -r requirements.txt
```
Create a `.env` file with `GROQ_API_KEY=your_key`.
Put your PDF at `data/research_paper.pdf`.

## Run
```bash
python -m tests.test_store   # build the index (once)
python main.py               # ask a question
```