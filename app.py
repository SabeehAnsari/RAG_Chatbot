"""Module 9: a chat web page for the RAG chatbot.

Run with:  streamlit run app.py
"""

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

# --- Sidebar: settings people may want to try ---
with st.sidebar:
    st.header("Settings")
    # Let users see how the number of chunks changes the answer.
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, config.TOP_K)
    st.write(f"**LLM:** {config.LLM_MODEL}")
    st.write(f"**Embeddings:** {config.EMBEDDING_MODEL}")
    if st.button("Clear chat"):
        st.session_state.messages = []


def show_sources(sources):
    """Show the chunks the LLM was given, in a section that opens on click."""
    cited = sum(source["cited"] for source in sources)
    with st.expander(f"Sources ({cited} of {len(sources)} cited)"):
        for source in sources:
            # Mark cited sources, so it's easy to check each claim.
            mark = "✅ cited" if source["cited"] else "not cited"
            st.markdown(
                f"**[{source['number']}] {source['topic']}** · {source['source']} · "
                f"score {source['score']:.3f} · {mark}"
            )
            # Show the chunk without its repeated "Question:" line.
            st.caption(source["text"].split("\nAnswer: ", 1)[-1])
            st.markdown(f"[Open the NIH page]({source['url']})")
            st.divider()


# Streamlit reruns this whole file after every action, so normal variables
# are reset. session_state keeps the chat history between reruns.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Draw the conversation so far.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

# The walrus operator (:=) saves the typed text and checks it in one step.
if question := st.chat_input("Ask a health question, e.g. What causes anemia?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching sources and writing an answer..."):
                result = ask(question, top_k)
        except Exception as error:
            # Show API problems (wrong key, no internet) instead of crashing.
            # The full message can repeat the API key, so it goes to the
            # terminal, not the page.
            print(f"Error while answering: {error}")
            st.error(
                f"Couldn't get an answer ({type(error).__name__}). "
                "Check your API key and internet connection."
            )
        else:
            st.markdown(result["answer"])
            # Warn if the LLM cited a source number we never gave it.
            if result["bad_citations"]:
                st.warning(f"The answer cites sources that don't exist: {result['bad_citations']}")
            show_sources(result["sources"])
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
            })
