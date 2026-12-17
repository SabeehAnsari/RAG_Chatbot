"""Module 3: split long documents into small, overlapping chunks."""

import config
from data_loader import load_documents


def split_words(text, size, overlap):
    """Slide a window over the text and return the pieces."""
    # If the overlap were as big as the window, it would never move forward.
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be at least 0 and smaller than chunk size")

    words = text.split()
    step = size - overlap
    pieces = []

    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start:start + size]))
        # Stop at the end, or we would add a tiny piece of repeated words.
        if start + size >= len(words):
            break

    return pieces


def chunk_documents(documents):
    """Turn documents into chunks, keeping track of where each came from."""
    chunks = []

    for doc in documents:
        pieces = split_words(doc["answer"], config.CHUNK_SIZE, config.CHUNK_OVERLAP)

        for number, piece in enumerate(pieces):
            chunks.append({
                "id": f"{doc['id']}-chunk{number}",
                # The question names the disease, which a middle piece may not.
                "text": f"Question: {doc['question']}\nAnswer: {piece}",
                # Each chunk needs its own source details for citations.
                "doc_id": doc["id"],
                "chunk_number": number,
                "source": doc["source"],
                "url": doc["url"],
                "topic": doc["topic"],
                "question": doc["question"],
            })

    return chunks


def count_tokens(chunks):
    """Count each chunk's tokens using the embedding model's own tokenizer."""
    # Imported here because only this check needs it.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(config.EMBEDDING_MODEL_PATH))
    return [
        len(tokenizer.encode(chunk["text"], truncation=False, verbose=False))
        for chunk in chunks
    ]


if __name__ == "__main__":
    documents = load_documents()
    chunks = chunk_documents(documents)
    print(f"\n{len(documents)} documents became {len(chunks)} chunks")

    tokens = count_tokens(chunks)
    too_long = sum(count > config.MAX_TOKENS for count in tokens)
    print(f"Tokens per chunk: average {sum(tokens) / len(tokens):.0f}, "
          f"most {max(tokens)}")
    print(f"Chunks over the {config.MAX_TOKENS}-token limit: {too_long}")

    # Show the first document that was split, so we can see the overlap.
    example_id = next(c["doc_id"] for c in chunks if c["chunk_number"] == 1)
    example = [c for c in chunks if c["doc_id"] == example_id][:2]
    for chunk in example:
        print(f"\n--- {chunk['id']} ---")
        print(chunk["text"])

    # The end of one chunk should match the start of the next one's answer.
    if config.CHUNK_OVERLAP:
        shared = example[0]["text"].split()[-config.CHUNK_OVERLAP:]
        print("\nWords shared by both chunks:")
        print(" ".join(shared))
