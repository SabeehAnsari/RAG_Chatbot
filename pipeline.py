"""Module 8: the whole RAG process in one function."""

import re
import sys

import config
from generator import DONT_KNOW, generate
from retriever import retrieve


def find_citations(answer):
    """Return the source numbers used in an answer, such as {1, 3}."""
    numbers = set()
    # Match [1] and also [1, 3], because the LLM may use either style.
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        numbers.update(int(number) for number in group.split(","))
    return numbers


def ask(question, top_k=config.TOP_K):
    """Answer a question and return everything needed to check the answer."""
    question = question.strip()
    # Stop early, so an empty question doesn't cost an API call.
    if not question:
        raise ValueError("Please enter a question.")

    chunks = retrieve(question, top_k)
    answer = generate(question, chunks)
    cited = find_citations(answer)

    # Keep all the chunks, even uncited ones. The evaluation must judge the
    # answer against everything the LLM saw.
    sources = [
        {"number": number, "cited": number in cited, **chunk}
        for number, chunk in enumerate(chunks, start=1)
    ]
    real_numbers = {source["number"] for source in sources}

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        # Compare exactly, so partial answers still count as answers.
        "answered": answer != DONT_KNOW,
        # Numbers the LLM made up. This should normally be empty.
        "bad_citations": sorted(cited - real_numbers),
    }


if __name__ == "__main__":
    result = ask(" ".join(sys.argv[1:]) or "What causes anemia?")

    print("\nQUESTION:", result["question"])
    print("\nANSWER:", result["answer"])
    print("\nAnswered:", result["answered"])
    print("Bad citations:", result["bad_citations"] or "none")

    print("\nSOURCES (* = cited in the answer):")
    for source in result["sources"]:
        mark = "*" if source["cited"] else " "
        print(f" {mark} [{source['number']}] {source['score']:.3f}  "
              f"{source['source']} - {source['topic']}")
        print(f"       {source['url']}")
