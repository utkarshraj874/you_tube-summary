from dotenv import load_dotenv

from langchain_mistralai import (
    MistralAIEmbeddings,
    ChatMistralAI
)

from langchain_community.vectorstores import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from utils.prompts import QA_SYSTEM_PROMPT

load_dotenv()

# ==========================================
# Embeddings
# ==========================================

embedding = MistralAIEmbeddings()

# ==========================================
# Vector Store
# ==========================================

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding
)

# ==========================================
# Retriever
# ==========================================

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# ==========================================
# LLM
# ==========================================

llm = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0
)

# ==========================================
# Prompt
# ==========================================

prompt = ChatPromptTemplate.from_template(
    QA_SYSTEM_PROMPT + """

Context:
{context}

Question:
{question}

Answer:
"""
)

# ==========================================
# Output Parser
# ==========================================

output_parser = StrOutputParser()

# ==========================================
# Helper Function
# ==========================================

def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

# ==========================================
# LCEL Chain
# ==========================================

chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | output_parser
)

# ==========================================
# Chat Loop
# ==========================================

print("RAG System Created")
print("Press 0 to exit")

while True:

    query = input("\nYou: ")

    if query == "0":
        break

    response = chain.invoke(query)

    print(f"\nAI: {response}")