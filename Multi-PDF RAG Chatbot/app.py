import os
from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

DB_DIR = "db"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0,
    
)

print("Multi-PDF RAG Ready!")
print("Type 'exit' to quit.\n")

while True:

    query = input("Ask: ")

    if query.lower() == "exit":
        break

    docs = retriever.invoke(query)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = f"""
You are a question-answering assistant.

Use ONLY the information contained in the context below.

If the answer cannot be found in the context, respond exactly:

"I could not find the answer in the provided documents."

Do not use outside knowledge.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    
    answer = ""

    for item in response.content:
        if item.get("type") == "text":
            answer = item.get("text", "")
            break

    print("\nAnswer:",end=" ")
    print(answer)

    print("\nSources:")

    seen = set()

    for doc in docs:

        source = doc.metadata.get(
            "pdf_name",
            doc.metadata.get("source", "Unknown")
        )

        if source not in seen:
            print("-", source)
            seen.add(source)

    print("\n" + "=" * 60 + "\n")