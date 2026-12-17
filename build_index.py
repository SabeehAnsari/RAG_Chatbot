"""Module 5: build the search index. Run again if data or chunks change."""

import time

from chunker import chunk_documents
from data_loader import load_documents
from embedder import embed
from vector_store import create_empty_collection

BATCH_SIZE = 200

# Details stored with each chunk, so the chatbot can cite its sources.
METADATA_FIELDS = ["doc_id", "chunk_number", "source", "url", "topic", "question"]


def build_index():
    print("1. Loading and chunking documents...")
    chunks = chunk_documents(load_documents())

    print(f"2. Embedding {len(chunks)} chunks (about a minute)...")
    start = time.time()
    vectors = embed([chunk["text"] for chunk in chunks])
    print(f"   Took {time.time() - start:.0f} seconds")

    print("3. Saving to ChromaDB...")
    # Replace the old index only now, so a failed embedding step can't lose it.
    collection = create_empty_collection()

    # Save in batches because ChromaDB limits how much one call can add.
    for start_row in range(0, len(chunks), BATCH_SIZE):
        end_row = start_row + BATCH_SIZE
        batch = chunks[start_row:end_row]
        collection.add(
            ids=[chunk["id"] for chunk in batch],
            embeddings=vectors[start_row:end_row],
            documents=[chunk["text"] for chunk in batch],
            metadatas=[
                {field: chunk[field] for field in METADATA_FIELDS}
                for chunk in batch
            ],
        )

    print(f"Done: {collection.count()} chunks saved")


if __name__ == "__main__":
    build_index()
