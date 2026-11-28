
import streamlit as st
from src.rag import ask_question

# Page configuration
st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

# Application title
st.title("📚 PDF Question Answering Assistant")

st.write(
    "Ask questions about your PDF using "
    "Qwen2.5:3B and Retrieval Augmented Generation."
)

# Sidebar
with st.sidebar:
    st.header("Settings")

    st.info("LLM: Qwen2.5:3B")
    st.info("Vector DB: FAISS")
    st.info("Embeddings: all-MiniLM-L6-v2")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
question = st.chat_input("Ask something about your PDF...")

if question:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):

        with st.spinner("Searching PDF and generating answer..."):

            try:
                answer = ask_question(question)
                st.markdown(answer)

            except Exception as e:
                answer = "An error occurred: {}".format(e)
                st.error(answer)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
