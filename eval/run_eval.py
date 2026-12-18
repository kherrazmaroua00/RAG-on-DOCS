"""Measure the RAG engine on eval/questions.json.

Run from the project folder:
    python -m eval.run_eval --retrieval-only        # fast, no API calls
    python -m eval.run_eval --name baseline         # full score out of 20
    python -m eval.run_eval --mode hybrid --name hybrid
    python -m eval.run_eval --mode rerank --retrieval-only --name rerank_30
    python -m eval.run_eval --retrieval-only --chunk-size 1000 --overlap 200 --name chunks_1000
    python -m eval.run_eval --retrieval-only --questions eval/questions_heldout.json --name test_check
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import faiss

from src.chunking.text_chunker import chunk_documents
from src.document_processing.pdf_loader import load_pdf
from src.embeddings.embedder import embed_chunks
from src.retrieval.hybrid_retriever import build_bm25, hybrid_retrieve
from src.retrieval.reranker import rerank_retrieve
from src.retrieval.retriever import retrieve

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
QUESTIONS = ROOT / "eval" / "questions.json"
RESULTS = ROOT / "eval" / "results"

# The grader is a different model from the one that writes the answers.
# Each Groq model has its own free daily limit, so a full run uses 20 requests of each.
GRADER_MODEL = "openai/gpt-oss-120b"


def build_index(chunk_size=500, overlap=100):
    """Read every PDF in data/ (skipping exact duplicates) and index it."""
    chunks, seen = [], set()

    for pdf in sorted(DATA.glob("*.pdf")):
        digest = hashlib.md5(pdf.read_bytes()).hexdigest()
        if digest in seen:
            print("Skipping duplicate file:", pdf.name)
            continue
        seen.add(digest)
        chunks.extend(chunk_documents(load_pdf(str(pdf)), chunk_size=chunk_size, overlap=overlap))

    embeddings = embed_chunks(chunks)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    print(f"Indexed {len(seen)} documents, {len(chunks)} chunks (size {chunk_size}, overlap {overlap})")
    return index, chunks


def retrieval_hit(question, results):
    """Did the top chunks include the expected file AND page?"""
    for chunk, _ in results:
        meta = chunk["metadata"]
        if meta["source"] == question["source"] and meta["page"] in question["pages"]:
            return True
    return False


def with_retry(function, *args, tries=4):
    """Free API limits can return errors: wait and try again."""
    for attempt in range(tries):
        try:
            return function(*args)
        except Exception as error:
            if attempt == tries - 1:
                raise
            print("   API error, waiting:", str(error)[:80])
            time.sleep(20 * (attempt + 1))


def judge(question, answer):
    """Ask the model to grade the answer against the expected one."""
    from src.generation.generator import client

    if question["answerable"]:
        rule = "The answer is CORRECT only if it gives the same facts as the expected answer."
    else:
        rule = ("The documents do not contain this information. The answer is CORRECT only if "
                "it says that it does not know or that the information is not in the context.")

    prompt = (
        f"Question: {question['question']}\n"
        f"Expected answer: {question['expected_answer']}\n"
        f"Candidate answer: {answer}\n\n"
        f"{rule}\nReply with one word: CORRECT or WRONG."
    )

    response = client.chat.completions.create(
        model=GRADER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip().upper().startswith("CORRECT")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="baseline", help="name of this run")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=500, help="characters per chunk")
    parser.add_argument("--overlap", type=int, default=100, help="characters shared between chunks")
    parser.add_argument("--questions", default=str(QUESTIONS), help="question file to use")
    parser.add_argument("--mode", choices=["dense", "hybrid", "rerank"], default="dense",
                        help="dense = embeddings only (baseline), hybrid = embeddings + BM25, "
                             "rerank = embeddings + re-ranker")
    parser.add_argument("--pool", type=int, default=30, help="chunks given to the re-ranker")
    parser.add_argument("--pause", type=float, default=7, help="seconds between API calls")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    index, chunks = build_index(args.chunk_size, args.overlap)
    bm25 = build_bm25(chunks) if args.mode == "hybrid" else None

    rows, passed = [], 0

    for q in questions:
        if args.mode == "hybrid":
            results = hybrid_retrieve(q["question"], index, chunks, bm25)
        elif args.mode == "rerank":
            results = rerank_retrieve(q["question"], index, chunks, pool=args.pool)
        else:
            results = retrieve(q["question"], index, chunks)
        hit = retrieval_hit(q, results) if q["answerable"] else None
        row = {"id": q["id"], "question": q["question"], "retrieval_hit": hit,
               "retrieved": [f"{c['metadata']['source']} p{c['metadata']['page']}" for c, _ in results]}

        if not args.retrieval_only:
            from src.generation.generator import generate_answer

            answer = with_retry(generate_answer, q["question"], results)
            time.sleep(args.pause)
            correct = with_retry(judge, q, answer)
            time.sleep(args.pause)

            row.update(answer=answer, answer_correct=correct)
            # an answerable question also needs the right source retrieved
            row["passed"] = correct and (hit if q["answerable"] else True)
            passed += row["passed"]

        rows.append(row)

        status = "-" if hit is None else ("hit" if hit else "MISS")
        extra = "" if args.retrieval_only else f"  answer={'ok' if row['answer_correct'] else 'WRONG'}"
        print(f"Q{q['id']:>2}  retrieval={status:<4}{extra}  {q['question'][:55]}")

        if hit is False:  # show what was found instead, to understand the miss
            print(f"      expected: {q['source']} p{q['pages']}")
            print(f"      found:    {', '.join(row['retrieved'])}")

    answerable = [r for r in rows if r["retrieval_hit"] is not None]
    hits = sum(r["retrieval_hit"] for r in answerable)

    print("\n--- Results ---")
    print(f"Retrieval: {hits}/{len(answerable)} answerable questions found the right file and page")

    summary = {"name": args.name, "mode": args.mode, "retrieval_hits": hits,
               "retrieval_total": len(answerable), "grader": GRADER_MODEL,
               "pool": args.pool, "chunk_size": args.chunk_size, "overlap": args.overlap,
               "questions": Path(args.questions).name}

    if not args.retrieval_only:
        print(f"Final score: {passed}/{len(questions)}")
        summary["score"] = passed
        summary["total"] = len(questions)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.name}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print("Saved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()