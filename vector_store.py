"""Module 5: open the ChromaDB database that holds our chunks."""

import chromadb
from chromadb.config import Settings

import config


def get_client():
    """Open the database folder, creating it if needed."""
    return chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        # Don't send usage statistics to ChromaDB's makers.
        settings=Settings(anonymized_telemetry=False),
    )


def create_empty_collection():
    """Make a new collection, deleting the old one if there is one."""
    client = get_client()
    existing = [collection.name for collection in client.list_collections()]

    # Start fresh, or chunks made with old settings would stay behind.
    if config.COLLECTION_NAME in existing:
        client.delete_collection(config.COLLECTION_NAME)

    return client.create_collection(
        config.COLLECTION_NAME,
        # We make our own vectors, so ChromaDB must not use its own model.
        embedding_function=None,
        # ChromaDB uses a different distance by default. We want cosine.
        configuration={"hnsw": {"space": "cosine"}},
    )


def get_collection():
    """Open the collection that build_index.py already filled."""
    return get_client().get_collection(
        config.COLLECTION_NAME, embedding_function=None
    )


if __name__ == "__main__":
    collection = get_collection()
    print(f"Collection '{collection.name}' holds {collection.count()} chunks")

    item = collection.get(limit=1, include=["documents", "metadatas", "embeddings"])
    print("\nID:      ", item["ids"][0])
    print("Text:    ", item["documents"][0][:150] + "...")
    print("Metadata:", item["metadatas"][0])
    print("Vector:  ", len(item["embeddings"][0]), "numbers")
