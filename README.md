# RAG Pipeline

Production RAG pipeline using LangChain, ChromaDB, and OpenAI GPT-4o-mini.

## Architecture
Document -> Chunking -> Embeddings -> ChromaDB -> Retrieval -> LLM -> Answer

## Stack
- LangChain, OpenAI GPT-4o-mini, ChromaDB, Python 3.10+

## Setup
pip install -r requirements.txt
Add OPENAI_API_KEY to .env
python pipeline.py

## Project Structure
ingest.py - Load and chunk documents
embed.py - Create embeddings and vector store
query.py - Query the RAG pipeline
pipeline.py - End-to-end orchestration
