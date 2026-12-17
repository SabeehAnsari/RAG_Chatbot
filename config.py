"""All project settings live here, so experiments only need one file changed."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Build paths from this file's location, so scripts work from any folder.
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma"
RESULTS_DIR = PROJECT_DIR / "results"

# Copy the values in .env into this program's environment.
load_dotenv(PROJECT_DIR / ".env")

# --- Dataset ---
DATASET_NAME = "lavita/MedQuAD"
# Three NIH sources that cover many common conditions.
DATA_SOURCES = ["NIHSeniorHealth", "NHLBI", "NIDDK"]
# Using the same seed means we pick the same documents every time.
RANDOM_SEED = 42
# A small subset keeps every step fast on a laptop.
MAX_DOCUMENTS = 300

# --- Chunking (sizes are counted in words) ---
# This embedding model ignores text after 256 tokens (word pieces).
MAX_TOKENS = 256
# We tested several sizes: at 120 words, nearly all chunks fit the limit.
CHUNK_SIZE = 120
# Repeat some words between neighbours, so an idea cut at the edge of one
# chunk has a better chance of staying whole in the next.
CHUNK_OVERLAP = 20

# --- Embeddings ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# A local copy means we don't need to download the model again.
EMBEDDING_MODEL_PATH = PROJECT_DIR / "models" / EMBEDDING_MODEL
# Use the local copy if there is one. Otherwise download it from Hugging Face.
EMBEDDING_MODEL_SOURCE = (
    str(EMBEDDING_MODEL_PATH)
    if EMBEDDING_MODEL_PATH.exists()
    else f"sentence-transformers/{EMBEDDING_MODEL}"
)

# --- Vector store ---
COLLECTION_NAME = "medquad"

# --- Retrieval ---
# More chunks give the LLM more facts, but also more off-topic text.
TOP_K = 4

# --- LLM ---
# Read from .env because an API key in code is easy to leak by accident.
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
# A dated version won't change during our tests. .env can override it.
LLM_MODEL = os.getenv("LLM_MODEL") or "gpt-4.1-mini-2025-04-14"
# 0 makes answers less random. We want facts, not creativity.
LLM_TEMPERATURE = 0.0


# This part runs only with "python config.py", not when another file imports it.
if __name__ == "__main__":
    print(f"Documents:       up to {MAX_DOCUMENTS}")
    print(f"Chunks:          {CHUNK_SIZE} words, {CHUNK_OVERLAP} overlap")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Top-k:           {TOP_K}")
    print(f"LLM model:       {LLM_MODEL or '(not set yet)'}")
    # Never print the key itself: terminal output often ends up in screenshots.
    print(f"API key:         {'set' if LLM_API_KEY else '(not set yet)'}")