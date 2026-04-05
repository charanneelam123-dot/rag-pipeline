import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

PROMPT_TEMPLATE = """Use ONLY the context below to answer. If not in context, say 'I do not have enough information.'

Context: {context}
Question: {question}
Answer:"""

def build_qa_chain(vector_store):
    prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=['context', 'question'])
    llm = ChatOpenAI(model='gpt-4o-mini', temperature=0, openai_api_key=os.getenv('OPENAI_API_KEY'))
    retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 5})
    return RetrievalQA.from_chain_type(llm=llm, chain_type='stuff', retriever=retriever, chain_type_kwargs={'prompt': prompt}, return_source_documents=True)

def query_pipeline(qa_chain, question: str):
    print(f'\nQuestion: {question}')
    result = qa_chain({'query': question})
    print(f'\nAnswer: {result["result"]}')
    for i, doc in enumerate(result['source_documents'], 1):
        print(f'  [{i}] {doc.metadata.get("source", "Unknown")} page {doc.metadata.get("page", "N/A")}')
    return result
