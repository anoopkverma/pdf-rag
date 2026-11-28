
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


# 1. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 2. Load FAISS vector database
vectorstore = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)


# 3. Create retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)


# # 4. Initialize local Ollama LLM
# llm = ChatOllama(
#     model="google/gemma-4-31b-it:free",
#     temperature=0,
#     num_predict=512
# )

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0.2,
)


# 5. Define prompt
prompt = ChatPromptTemplate.from_template("""
You are a PDF question-answering assistant.

Answer the question using ONLY the provided context.

Rules:
- Do not make up information.
- Give clear and concise answers.
- If the answer is not present in the context,
  say that the information is not available.
- Use the context as your source of truth.

Context:
{context}

Question:
{question}

Answer:
""")


# 6. Create RAG function
def ask_question(question):

    # Retrieve relevant documents
    retrieved_docs = retriever.invoke(question)

    # Combine retrieved chunks
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Generate answer
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return answer


# 7. Interactive question answering
if __name__ == "__main__":

    print("PDF RAG Chatbot using Qwen2.5:3B")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nAsk a question: ")

        if question.lower() == "exit":
            break

        answer = ask_question(question)

        print("\nAnswer:")
        print(answer)
