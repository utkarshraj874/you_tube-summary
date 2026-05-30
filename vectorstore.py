from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma

PERSIST_DIRECTORY = "db"

def create_vectorstore(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )


    splits = text_splitter.split_documents(docs)

    embeddings = MistralAIEmbeddings()

    vectorstore = Chroma.from_documents(
        documents = splits,
        embedding = embeddings,
        persist_directory = PERSIST_DIRECTORY
    )

    vectorstore.persist()

    return vectorstore

def load_vectorstore():
    embeddings = MistralAIEmbeddings()

    vectorstore = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    return vectorstore