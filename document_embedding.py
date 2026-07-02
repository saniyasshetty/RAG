from pdf2image import convert_from_path
import pytesseract
from PIL import Image
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader
)

from langchain_core.documents import Document
from PIL import Image
import pytesseract
import os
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

        ext = os.path.splitext(path)[1].lower()

        if ext == ".pdf":

            docs = PyPDFLoader(path).load()

            extracted_text = "".join([d.page_content.strip() for d in docs])

    # If almost no text was extracted, treat it as a scanned PDF
            if len(extracted_text) < 100:

               

                images = convert_from_path(path)

                text = ""

                for img in images:
                    text += pytesseract.image_to_string(img)
                
                docs = [Document(page_content=text)]

        elif ext == ".docx":
            docs = Docx2txtLoader(path).load()

        elif ext == ".pptx":
            docs = UnstructuredPowerPointLoader(path).load()

        elif ext in [".png", ".jpg", ".jpeg"]:
            text = pytesseract.image_to_string(Image.open(path))
            docs = [Document(page_content=text)]

        else:
            print(f"Unsupported file: {path}")
            continue

        # IMPORTANT: tag source BEFORE splitting
        for d in docs:
            d.metadata["source"] = path

        docs = splitter.split_documents(docs)

        vector_store.add_documents(docs)

    return vector_store