Helpmate AI – Insurance Policy Semantic Search

This project implements a semantic search and question-answering system on insurance policy documents.
It extracts text and tables from PDFs, stores them in a vector database (ChromaDB), and allows users to ask natural language questions. The system retrieves the most relevant passages, reranks them, and generates a final answer with citations.
Python

Libraries:

pdfplumber → Extract text & tables from PDFs

pandas → Data processing

chromadb → Vector database

openai → Embeddings + GPT answer generation

sentence-transformers → Cross-encoder reranking

tiktoken, json, pathlib → Utilities

Models Used:

text-embedding-ada-002 → OpenAI embeddings

cross-encoder/ms-marco-MiniLM-L-6-v2 → Reranker

gpt-3.5-turbo → Answer generation

Workflow

Extract text & tables

Uses pdfplumber to process each page

Keeps text and tables in reading order

Attaches metadata (policy name, page number)

Build embeddings & store in ChromaDB

Converts extracted text into embeddings

Saves them into ChromaDB with metadata

Query handling

User enters a natural language query

Checks cache collection first

If not found, queries main collection

Reranking

Cross-encoder reranks top results

Answer generation

GPT synthesizes a final response

Includes citations with policy name & page number
