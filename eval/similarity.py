"""Run five searches and save the top results for a person to inspect (Step 9.6).

Run from the project root, after python -m app.rag.index: python -m eval.similarity
This runs on this computer and makes no Claude calls.
"""

import sys

from app.rag.index import EMBEDDING_MODEL, open_collection, search
from eval.common import save_results

# Each search tests something different. Keep these questions out of the golden set.
SEARCHES = [
    ("old and new versions", "How many days of annual leave do I get?"),
    ("exact form code", "What is form HR-205 for?"),
    ("different words from the policy", "Someone stole my laptop, what now?"),
    ("similar policies", "What can I spend on a hotel when I travel abroad?"),
    ("not in any policy", "Does the company pay for a gym membership?"),
]


def main() -> None:
    collection = open_collection()
    if collection.count() == 0:
        sys.exit("The index is empty. Run python -m app.rag.index first.")
    record = []
    for test, query in SEARCHES:
        print(f"\n{query} ({test})")
        results = []
        for result in search(collection, query):
            chunk = result.chunk
            print(f"  {result.similarity:.2f}  {chunk.chunk_id}: {chunk.section} [{chunk.status}]")
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "section": chunk.section,
                    "status": chunk.status,
                    "similarity": round(result.similarity, 3),
                }
            )
        record.append({"test": test, "query": query, "results": results})
    path = save_results(
        "similarity.json", {"embedding_model": EMBEDDING_MODEL, "searches": record}
    )
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
