# Multilingual RAG

This is a retrieval augmented generation system built to work across English, Urdu, and Roman Urdu. It ingests PDF documents, breaks them into chunks, embeds them, and answers user questions by retrieving the most relevant passages and passing them to an LLM. The system detects what language a question was asked in and replies in that same language.

## Features

The system can read both Urdu and English PDFs and process them into a searchable vector store. It uses BGE M3 for multilingual embeddings, which works well across Urdu script, English, and Roman Urdu phrasing. Retrieval is hybrid, combining dense vector search with BM25 keyword matching so the system catches both semantic matches and exact term matches. Answers come back in English, Urdu, or Roman Urdu depending on how the question was phrased. The whole pipeline runs through a FastAPI server with a simple query endpoint.

## How it works

Documents go through an ingestion step where text is extracted from PDFs, cleaned, language tagged, and split into chunks. Those chunks are embedded using BGE M3 and stored in a ChromaDB vector store. When a user sends a query, the system detects the query language, retrieves the most relevant chunks using hybrid search, and sends those chunks along with the question to an LLM through OpenRouter. The LLM is instructed to answer only using the retrieved context and to respond in the same language the question was asked in.

## Project structure

The `ingest.py` script handles reading PDFs and producing chunks. The `embed.py` script takes those chunks and stores them as vectors in ChromaDB. The `retrieve.py` script handles hybrid search at query time. The `app.py` file runs the FastAPI server and exposes the query endpoint. The `utils` folder contains shared logic for logging, text cleaning, language detection, and the core RAG functions used across the project. The `config.py` file holds all the settings in one place so nothing is hardcoded across files.

## Setup

Clone the repository and install the dependencies.

```
pip install -r requirements.txt
```

Create a `.env` file in the project root with your OpenRouter API key.

```
OPENROUTER_API_KEY=your_key_here
```

Place your PDF documents inside a `docs` folder at the project root.

## Running the pipeline

Run ingestion first to extract and chunk the documents.

```
python ingest.py
```

Then run the embedding step to build the vector store.

```
python embed.py
```

Once the vector store is built, start the server.

```
python app.py
```

The server will be available at `http://localhost:8000`. You can send a query to the `/api/query` endpoint with a JSON body containing your question.

```
curl -X POST http://localhost:8000/api/query -H "Content-Type: application/json" -d '{"query": "What is the main topic of the document?"}'
```

## Notes

This project is still being actively improved. Current areas of work include reranking retrieved chunks for better accuracy, compressing context before it reaches the LLM, and refining language detection for Roman Urdu queries since standard language detection libraries do not handle Roman Urdu reliably on their own.
