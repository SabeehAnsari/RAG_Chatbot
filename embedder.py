"""Module 4: turn text into vectors that capture its meaning."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

import config


# Loading the model is slow, so keep it in memory and reuse it.
@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(str(config.EMBEDDING_MODEL_PATH))


def embed(texts):
    """Turn a list of texts into a table with one vector per row."""
    return get_model().encode(
        texts,
        # Make every vector length 1, so only its direction matters.
        normalize_embeddings=True,
    )


def cosine_similarity(vector_a, vector_b):
    """Score how similar two vectors from embed() are."""
    # Multiply matching numbers and add them up. This dot product equals
    # cosine similarity here because both vectors have length 1.
    return float(sum(a * b for a, b in zip(vector_a, vector_b)))


if __name__ == "__main__":
    sentences = [
        "What are the symptoms of a heart attack?",
        "Signs of myocardial infarction include chest pain.",
        "I enjoy playing football at the weekend.",
    ]
    vectors = embed(sentences)

    print(f"\nModel reads up to {get_model().max_seq_length} tokens")
    print(f"{len(vectors)} sentences, {len(vectors[0])} numbers in each vector")
    print("First 5 numbers of sentence 1:", [round(float(n), 3) for n in vectors[0][:5]])

    print()
    for number, sentence in enumerate(sentences, start=1):
        print(f"{number}. {sentence}")

    print("\nSimilarity scores:")
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        score = cosine_similarity(vectors[a], vectors[b])
        print(f"  Sentences {a + 1} and {b + 1}: {score:.3f}")

    # Similar does not mean "agrees": these two say opposite things.
    opposites = [
        "This medicine is safe during pregnancy.",
        "This medicine is not safe during pregnancy.",
    ]
    first, second = embed(opposites)
    print("\nOpposite meanings:")
    for sentence in opposites:
        print(f"  {sentence}")
    print(f"  Score: {cosine_similarity(first, second):.3f}")
