"""Module 6: find the chunks that best match a question."""

import sys

import config
from embedder import embed
from vector_store import get_collection


def retrieve(question, top_k=config.TOP_K):
    """Return the closest chunks, best match first."""
    # Use the same model as the chunks, so the vectors can be compared.
    question_vector = embed([question])

    found = get_collection().query(
        query_embeddings=question_vector,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    results = []
    # ChromaDB can search many questions at once. We sent one, so use [0].
    for chunk_id, text, metadata, distance in zip(
        found["ids"][0],
        found["documents"][0],
        found["metadatas"][0],
        found["distances"][0],
    ):
        results.append({
            "id": chunk_id,
            "text": text,
            # Flip distance into similarity, so a higher score is better.
            "score": 1 - distance,
            # Copy in the source, URL, topic, and other saved details.
            **metadata,
        })

    return results


def show(question):
    print(f"\nQUESTION: {question}")
    for rank, result in enumerate(retrieve(question), start=1):
        # Hide the repeated question line, to make the answer easier to read.
        answer = result["text"].split("\nAnswer: ", 1)[-1]
        print(f"  {rank}. {result['score']:.3f}  {result['topic']}  [{result['id']}]")
        print(f"     Asked: {result['question']}")
        print(f"     {answer[:110]}...")


if __name__ == "__main__":
    # Use the question typed after the command, or run a few examples.
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
    else:
        show("What causes anemia?")
        show("Why do I feel dizzy when I stand up?")
        show("How is malaria treated?")
        show("Who won the football world cup?")
