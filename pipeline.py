import os
from ingest import load_documents, chunk_documents
from embed import create_vector_store, load_vector_store
from query import build_qa_chain, query_pipeline

def run_pipeline(file_path: str, questions: list):
    db_path = './chroma_db'
    if os.path.exists(db_path):
        vector_store = load_vector_store(db_path)
    else:
        documents = load_documents(file_path)
        chunks = chunk_documents(documents)
        vector_store = create_vector_store(chunks, db_path)
    qa_chain = build_qa_chain(vector_store)
    for question in questions:
        query_pipeline(qa_chain, question)

if __name__ == '__main__':
    run_pipeline('sample.pdf', ['What are the main topics?', 'Summarize the key findings.'])
