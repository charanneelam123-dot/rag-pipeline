import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

def create_vector_store(chunks, persist_dir='./chroma_db'):
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv('OPENAI_API_KEY'))
    vector_store = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=persist_dir)
    vector_store.persist()
    print(f'Vector store created at {persist_dir}')
    return vector_store

def load_vector_store(persist_dir='./chroma_db'):
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv('OPENAI_API_KEY'))
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)
