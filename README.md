# RAG on Docs

Upload PDF files and ask questions about them in a chat. Answers are written from the retrieved passages and come with their sources.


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
src/retrieval/             search (dense, plus hybrid and re-ranker tried in the experiments)
src/generation/            answer writing
tests/                     scripts to try each step
eval/                      test questions, exam script and saved results
```

## Evaluation

I measured the search quality on 14 PDF documents (10 well-known AI papers and 4 recent research papers, 2307 chunks) with 20 test questions: 16 have an answer in the documents and 4 are traps whose answer is not in the documents. The questions are in `eval/questions.json`.

A question counts as found when the right file and page are in the top 5 retrieved chunks. This search score does not use any API, so it always gives the same result.

| Experiment | Search score (16 questions) |
|---|---|
| Baseline: embeddings only, chunks of 500 characters | 13/16 |
| Hybrid search (embeddings + BM25) | 13/16 |
| Re-ranker (cross-encoder on the top 30) | 13/16 |
| Chunks of 300 characters | 12/16 |
| Chunks of 1000 characters | 11/16 |
| Chunks of 1500 characters | 10/16 |

What I learned:

- Hybrid search and the re-ranker fixed one question each but broke another one, so there was no real gain. With only 16 questions, a change of 1 is noise.
- Chunks of 500 characters worked best, so the app keeps them.
- The remaining misses happen when several passages look almost the same (for example Adam and AdaMax), or when the exact answer is only in the abstract.
- Another set of 20 questions (`eval/questions_heldout.json`) is kept apart and is used only once at the end, so the final score is not tuned on the same questions.

Run the exam yourself:

```bash
python -m eval.run_eval --retrieval-only --name baseline_search   # search score, no API
python -m eval.run_eval --name baseline                           # full score, answers graded by a second model
python -m eval.run_eval --retrieval-only --mode rerank --name rerank_search
```

The PDFs are not in the repository, so put your own PDFs in a `data/` folder first.

## Limitations

- Scanned PDFs (images only) are not supported
- Each question reads only 5 chunks, so full document summaries are weak
- The chat does not use earlier messages to understand a new question
- Uploaded documents are not saved between sessions
- Retrieved passages are sent to Groq, so do not upload private documents
