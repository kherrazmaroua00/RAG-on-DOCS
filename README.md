# RAG on Docs

Upload PDF files and ask questions about them in a chat. Answers are written from the retrieved passages and come with their sources.

**Live demo:** [https://your-app-name.streamlit.app](https://rag-on-docsgit-mtatnsxyltgkhffb9h5tpq.streamlit.app)

## Features

- Upload one or several PDFs
- Chat interface built with Streamlit
- Sources shown for each answer (file name, page and text)
- Says it does not know when the retrieved text has no answer

## How it works

```
PDF -> text -> chunks -> embeddings -> FAISS -> top 5 chunks -> LLM -> answer
```

| Step | Tool |
|---|---|
| Text extraction | pypdf |
| Chunking | 500 characters, 100 overlap, no cut words |
| Embeddings | all-MiniLM-L6-v2 (Sentence-Transformers) |
| Vector search | FAISS |
| Answer generation | openai/gpt-oss-20b on Groq |
| Interface | Streamlit |

## Installation

```bash
git clone https://github.com/kherrazmaroua00/RAG-on-DOCS.git
cd RAG-on-DOCS
pip install -r requirements.txt
```

Create a `.env` file with your free key from console.groq.com:

```
GROQ_API_KEY=your_key_here
```

## Usage

Web app:

```bash
streamlit run app.py
```

Command line (uses `data/research_paper.pdf`):

```bash
python -m tests.test_store   # build the index once
python main.py
```

## Project structure

```
app.py                     web interface
main.py                    command line version
src/document_processing/   PDF loading
src/chunking/              text splitting
src/embeddings/            embeddings
src/vector_store/          FAISS index
src/retrieval/             search
src/generation/            answer writing
tests/                     scripts to try each step
```

## Limitations

- Scanned PDFs (images only) are not supported
- Each question reads only 5 chunks, so full document summaries are weak
- The chat does not use earlier messages to understand a new question
- Uploaded documents are not saved between sessions
- Retrieved passages are sent to Groq, so do not upload private documents
