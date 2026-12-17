"""Module 9: a chat web page for the RAG chatbot.

Run with:  streamlit run app.py
"""

import openai
import streamlit as st

import config
from pipeline import ask

st.set_page_config(page_title="Medical RAG Chatbot", page_icon="🩺")

st.title("🩺 Medical RAG Chatbot")
# Health answers can be wrong or out of date, so say so up front.
st.caption(
    "Answers come only from a small set of NIH articles (MedQuAD, 2019). "
    "General information, not medical advice."
)

# Without the index there is nothing to search, so explain the fix and stop
# instead of failing on every question with a confusing error.
if not config.CHROMA_DIR.exists():
    st.error("The search index is missing. Run `python build_index.py` first.")
    st.stop()

# --- Sidebar: settings people may want to try ---
with st.sidebar:
    st.header("Settings")
    # Let users see how the number of chunks changes the answer.
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, config.TOP_K)
    st.write(f"**LLM:** {config.LLM_MODEL}")
    st.write(f"**Embeddings:** {config.EMBEDDING_MODEL}")
    if st.button("Clear chat"):
        st.session_state.messages = []

MARKDOWN_CHARACTERS = "\\`*_{}[]()#+-.!|$<>"


def escape_markdown(text):
    """Show text exactly as written, not as Markdown formatting."""
    # Source text is a quote, so a stray * or _ must not turn into italics.
    return "".join("\\" + c if c in MARKDOWN_CHARACTERS else c for c in text)


def escape_dollars(text):
    """Stop two dollar signs, as in "$20 to $50", turning into a formula."""
    # Only $ is escaped, so the LLM's own lists and bold text still work.
    return text.replace("$", "\\$")


def show_sources(sources):
    """Show the chunks the LLM was given, in a section that opens on click."""
    cited = sum(source["cited"] for source in sources)
    with st.expander(f"Sources ({cited} of {len(sources)} cited)"):
        for source in sources:
            # Mark cited sources, so it's easy to check each claim.
            mark = "✅ cited" if source["cited"] else "not cited"
            st.markdown(
                f"**[{source['number']}] {escape_markdown(source['topic'])}** · "
                f"{source['source']} · score {source['score']:.3f} · {mark}"
            )
            # Show the chunk without its repeated "Question:" line.
            st.caption(escape_markdown(source["text"].split("\nAnswer: ", 1)[-1]))
            # A button is safe even if the URL has spaces or brackets in it.
            if source.get("url"):
                st.link_button("Open the NIH page", source["url"])
            st.divider()


def show_message(message):
    """Draw one chat message. Used for new answers and for the history, so
    both always look the same."""
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
            return
        if message["role"] == "user":
            st.markdown(escape_markdown(message["content"]))
            return
        st.markdown(escape_dollars(message["content"]))
        # Saved with the message, so the warning stays after a rerun.
        if message.get("bad_citations"):
            st.warning(
                f"The answer cites sources that don't exist: {message['bad_citations']}"
            )
        if message.get("sources"):
            show_sources(message["sources"])


def error_message(error):
    """Turn an error into advice that matches what actually went wrong."""
    if isinstance(error, ValueError):
        # ask() raises ValueError with a message meant for the user.
        return str(error)
    if isinstance(error, openai.APIError):
        # Covers a wrong key, no internet, timeouts and rate limits.
        return (f"The LLM service failed ({type(error).__name__}). "
                "Check your API key and internet connection.")
    return f"Something went wrong ({type(error).__name__}). See the terminal for details."


# Streamlit reruns this whole file after every action, so normal variables
# are reset. session_state keeps the chat history between reruns.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Draw the conversation so far.
for message in st.session_state.messages:
    show_message(message)

# The walrus operator (:=) saves the typed text and checks it in one step.
if question := st.chat_input("Ask a health question, e.g. What causes anemia?"):
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    show_message(user_message)

    try:
        with st.spinner("Searching sources and writing an answer..."):
            result = ask(question, top_k)
        reply = {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "bad_citations": result["bad_citations"],
        }
    except Exception as error:
        # The full message can repeat the API key, so it goes to the
        # terminal, not the page.
        print(f"Error while answering: {error}")
        reply = {"role": "assistant", "content": error_message(error), "error": True}

    # Save errors too, so a failed question never sits without a reply.
    st.session_state.messages.append(reply)
    show_message(reply)
