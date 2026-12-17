"""Module 2: download MedQuAD and turn it into a clean list of documents."""

import random

from datasets import load_dataset

import config


def clean(text):
    """Turn messy line breaks and repeated spaces into single spaces."""
    # Some answers contain leftover web page spacing, which is just noise.
    return " ".join((text or "").split())


def load_documents():
    """Return a list of dictionaries, one for each question and answer."""
    # The first run downloads the data. Later runs reuse the saved copy.
    rows = load_dataset(config.DATASET_NAME, split="train")

    # Group rows as source -> topic -> documents. A topic is one web page,
    # such as "Kidney Stones", which often has several questions.
    topics = {source: {} for source in config.DATA_SOURCES}
    seen = set()

    for row in rows:
        source = row["document_source"]
        if source not in topics:
            continue

        question = clean(row["question"])
        answer = clean(row["answer"])

        # Without an answer, there are no facts for the chatbot to find.
        if not question or not answer:
            continue

        # Exact copies would waste places in the search results.
        if (question, answer) in seen:
            continue
        seen.add((question, answer))

        document = {
            # Question IDs could repeat across sources, so add the source name.
            "id": f"{source}-{row['question_id']}",
            "source": source,
            "url": row["document_url"],
            "topic": row["question_focus"],
            "question": question,
            "answer": answer,
        }
        topics[source].setdefault(row["document_id"], []).append(document)

    # Take an equal share from each source, so none of them dominates.
    per_source = config.MAX_DOCUMENTS // len(config.DATA_SOURCES)
    documents = []

    for source in config.DATA_SOURCES:
        topic_ids = sorted(topics[source])
        # A fixed seed gives the same "random" choice every time.
        # Otherwise, we could not compare results fairly between runs.
        random.Random(config.RANDOM_SEED).shuffle(topic_ids)

        # Keep a topic's questions together, so we have its symptoms,
        # causes, and treatment. Only the last topic may be cut short.
        chosen = [doc for topic_id in topic_ids for doc in topics[source][topic_id]]
        documents.extend(chosen[:per_source])

    return documents


if __name__ == "__main__":
    documents = load_documents()
    names = sorted({doc["topic"] for doc in documents})

    print(f"\nLoaded {len(documents)} documents about {len(names)} topics")
    for source in config.DATA_SOURCES:
        count = sum(doc["source"] == source for doc in documents)
        print(f"  {source}: {count}")

    lengths = sorted(len(doc["answer"].split()) for doc in documents)
    print(f"Answer length in words: shortest {lengths[0]}, "
          f"middle {lengths[len(lengths) // 2]}, longest {lengths[-1]}")

    print("\nTopics:", ", ".join(names))

    # Show one example per source, because each website writes differently.
    for source in config.DATA_SOURCES:
        doc = next(doc for doc in documents if doc["source"] == source)
        print(f"\n--- {doc['id']} ---")
        print("Topic:   ", doc["topic"])
        print("URL:     ", doc["url"])
        print("Question:", doc["question"])
        print("Answer:  ", doc["answer"][:250] + "...")
