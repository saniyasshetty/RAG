from langchain_community.document_loaders import PyPDFLoader
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter


def aget_vectordb_from_documents(document_paths, embedding):

    vector_store = InMemoryVectorStore(embedding=embedding)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200
    )

    for path in document_paths:

        docs = PyPDFLoader(path).load()

        # IMPORTANT: tag source BEFORE splitting
        for d in docs:
            d.metadata["source"] = path

        docs = splitter.split_documents(docs)

        vector_store.add_documents(docs)

    return vector_store