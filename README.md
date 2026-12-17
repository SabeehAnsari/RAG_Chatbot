# Medical RAG Chatbot

A chatbot that answers health questions using only trusted NIH articles, cites the passage behind each claim, and says *"I don't know"* when its sources don't cover the question.

It is built from scratch in plain Python, without LangChain or LlamaIndex, so every step of retrieval-augmented generation (RAG) is visible in the code.

> **Not medical advice.** This is a learning project. Its sources date from 2019 and cover only 37 topics.

## How it works

An LLM on its own can invent facts that sound right. RAG reduces this by finding relevant passages first, then asking the LLM to answer from those passages only, like an open-book exam.

```text
 BUILD ONCE (build_index.py)
 ┌──────────┐   ┌───────────────┐   ┌──────────────────┐   ┌──────────┐
 │ MedQuAD  │──▶│ Split into    │──▶│ Embed each chunk │──▶│ ChromaDB │
 │ 300 docs │   │ 966 chunks    │   │ (MiniLM, 384-d)  │   │  index   │
 └──────────┘   └───────────────┘   └──────────────────┘   └────┬─────┘
                                                                │
 EVERY QUESTION (pipeline.py)                                   │
 ┌──────────┐   ┌───────────────┐   ┌──────────────────┐        │
 │ Question │──▶│ Embed the     │──▶│ Find the 4 most  │◀───────┘
 └──────────┘   │ question      │   │ similar chunks   │
                └───────────────┘   └────────┬─────────┘
                                             ▼
                ┌───────────────┐   ┌──────────────────┐
                │ Answer with   │◀──│ LLM answers from │
                │ citations     │   │ those chunks only│
                └───────────────┘   └──────────────────┘
```

1. **Chunking.** Long answers are split into 120-word pieces that overlap by 20 words, so each piece fits the embedding model's 256-token limit.
2. **Embedding.** Each chunk becomes a list of 384 numbers that captures its meaning. Texts with similar meanings get similar numbers.
3. **Retrieval.** The question is embedded the same way, and ChromaDB returns the 4 chunks pointing in the most similar direction (cosine similarity).
4. **Generation.** The LLM gets the numbered chunks and strict rules: use only these sources, cite them like `[1]`, ignore chunks about a different condition, and reply *"I don't know"* if the answer isn't there.

## Quick start

You need Python 3.10 or newer and an OpenAI API key, or a key for any OpenAI-compatible service.

```powershell
git clone https://github.com/SabeehAnsari/RAG_Chatbot.git
cd RAG_Chatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

copy .env.example .env            # macOS/Linux: cp .env.example .env
# Open .env and paste your key after LLM_API_KEY=

python build_index.py             # one-time, about 2 minutes
streamlit run app.py              # opens http://localhost:8501
```

The first run downloads the MedQuAD dataset and the embedding model, about 90 MB.

### Try a single question in the terminal

```powershell
python pipeline.py "What causes anemia?"
```

Every module also runs on its own to show its output, for example `python embedder.py` or `python retriever.py "your question"`.

## Project structure

| File | Role |
|---|---|
| [`config.py`](config.py) | All settings: chunk size, top-k, model names |
| [`data_loader.py`](data_loader.py) | Loads and cleans 300 MedQuAD Q&A pairs from 3 NIH sources |
| [`chunker.py`](chunker.py) | Splits documents into overlapping chunks |
| [`embedder.py`](embedder.py) | Turns text into vectors with `all-MiniLM-L6-v2` |
| [`vector_store.py`](vector_store.py) | Opens the ChromaDB collection |
| [`build_index.py`](build_index.py) | Builds the search index once |
| [`retriever.py`](retriever.py) | Finds the top-k chunks for a question |
| [`llm.py`](llm.py) | The only file that calls the LLM, so it's easy to swap |
| [`generator.py`](generator.py) | Builds the grounded prompt and gets the answer |
| [`pipeline.py`](pipeline.py) | `ask(question)`: retrieval, generation and citation checks |
| [`app.py`](app.py) | Streamlit chat with expandable, cited sources |

## Design choices

| Choice | Why |
|---|---|
| **120-word chunks, 20 overlap** | At 150 words, 25 chunks went over the model's token limit and were cut off. At 120, only 2 do |
| **Question added to every chunk** | A chunk from the middle of an answer may not name the disease |
| **`all-MiniLM-L6-v2` embeddings** | Small, free, and runs on a laptop CPU in about 40 seconds for all chunks |
| **ChromaDB** | Keeps vectors, text and source links together, saved to disk |
| **Top-k = 4** | Enough context for most answers without too much off-topic text |
| **`gpt-4.1-mini`, temperature 0** | Low cost and steady wording. A dated version keeps results repeatable |
| **Citation check** | `pipeline.py` flags any citation number that doesn't match a real source |

## Results so far

**Retrieval** on 100 questions taken from the dataset:

| Measure | Result |
|---|---|
| Correct topic in the top 4 chunks | 100 / 100 |
| Exact source document in the top 4 | 81 / 100 |
| Exact source document ranked first | 64 / 100 |

This test is easier than real use, because each question's own words appear in its chunks.

**Answering** on hand-picked questions: the chatbot answered in-scope questions with citations. It said *"I don't know"* for asthma and malaria, which aren't in the data, and for off-topic or "ignore your rules" prompts. For asthma, it rejected retrieved chunks about COPD, a different lung disease.

**Coming next:** an automated evaluation of about 30 questions, using an LLM as a judge to measure how often every claim is supported by the sources.

## Limitations

- **Small, dated data.** 300 documents on 37 topics, from MedQuAD (2019). Anything else gets *"I don't know"*.
- **Similar doesn't mean true.** Embeddings scored *"safe during pregnancy"* and *"not safe during pregnancy"* as 0.97 similar. Only the LLM reads for meaning.
- **Rules can be broken.** The LLM sometimes puts all its citations at the end instead of after each sentence. A citation number can also be real but point to a source that doesn't support the claim.
- **Similarity scores aren't confidence.** A wrong match (asthma to COPD, 0.56) can score higher than a correct one (dizziness to hypotension, 0.55), so the app doesn't use a fixed score cut-off.

## Data

[MedQuAD](https://github.com/abachaa/MedQuAD) (Ben Abacha & Demner-Fushman, 2019), loaded from the [`lavita/MedQuAD`](https://huggingface.co/datasets/lavita/MedQuAD) copy on Hugging Face. This project uses 100 Q&A pairs each from NIHSeniorHealth, NHLBI and NIDDK.
