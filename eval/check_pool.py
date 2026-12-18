"""Check how deep the right chunk is in the search ranking (no API calls).

Run from the project folder:
    python -m eval.check_pool

For each question it prints the rank of the first chunk that has the expected
file and page. Rank 1 is the best. A re-ranker can only help if the right
chunk is already in the top 20.
"""
import argparse
import json
from pathlib import Path

from eval.run_eval import QUESTIONS, build_index
from src.embeddings.embedder import model


def rank_of_right_chunk(question, index, chunks, depth):
    query = model.encode([question["question"]], normalize_embeddings=True)
    _, ids = index.search(query, depth)

    for rank, chunk_id in enumerate(ids[0], start=1):
        meta = chunks[chunk_id]["metadata"]
        if meta["source"] == question["source"] and meta["page"] in question["pages"]:
            return rank

    return None  # not found in the first `depth` chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(QUESTIONS), help="question file to use")
    parser.add_argument("--depth", type=int, default=50, help="how many chunks to look at")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    questions = [q for q in questions if q["answerable"]]

    index, chunks = build_index()
    ranks = [rank_of_right_chunk(q, index, chunks, args.depth) for q in questions]

    print()
    for q, rank in zip(questions, ranks):
        where = f"rank {rank}" if rank else f"not in top {args.depth}"
        print(f"Q{q['id']:>2}  {where:<16} {q['question'][:50]}")

    print("\n--- Right chunk found within the top N ---")
    for n in (1, 5, 10, 20, args.depth):
        found = sum(1 for r in ranks if r and r <= n)
        print(f"top {n:>2}: {found}/{len(ranks)}")


if __name__ == "__main__":
    main()
