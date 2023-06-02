import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

def load_docs(folder: str):
    docs = []
    for p in Path(folder).glob('*.pdf'):
        docs.extend(PyPDFLoader(str(p)).load())
    return docs

def build_store(docs):
    emb = OpenAIEmbeddings()
    return Chroma.from_documents(docs, emb, persist_directory='./chroma_db')

if __name__ == '__main__':
    d = load_docs(os.environ.get('DOCS_DIR', './docs'))
    build_store(d)
    print('ingested', len(d))
