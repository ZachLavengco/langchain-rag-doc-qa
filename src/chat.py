import os
from langchain.chains import ConversationalRetrievalChain
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

def chain_from_store():
    vs = Chroma(persist_directory='./chroma_db', embedding_function=OpenAIEmbeddings())
    llm = ChatOpenAI(temperature=0)
    return ConversationalRetrievalChain.from_llm(llm, retriever=vs.as_retriever())

if __name__ == '__main__':
    c = chain_from_store()
    out = c({'question': 'What is this corpus about?', 'chat_history': []})
    print(out['answer'])
