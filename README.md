# PDF Documentation Assistant

A local document-question-answering application built with **Retrieval-Augmented Generation (RAG)**. It allows users to query PDF documents through a web interface and receive answers generated from retrieved document content.

**Author:** Carlos Adolfo Peralta · [LinkedIn](https://www.linkedin.com/in/carlosperalta1993/) · [GitHub](https://github.com/CarlosAdolfoPeralta)


## Features

- PDF text extraction and chunking
- Semantic embeddings using Sentence Transformers
- Vector similarity search with FAISS
- Retrieval-Augmented Generation using Ollama
- REST API built with FastAPI
- Web interface built with Streamlit
- Docker and Docker Compose deployment
- Automated tests and GitHub Actions CI

## Architecture

```text
                 PDF Documents
                       |
                       v
             Text Extraction (PyMuPDF)
                       |
                       v
                 Text Chunking
                       |
                       v
          Sentence Transformers Embeddings
                       |
                       v
                FAISS Vector Index
                       |
                       |
User --> Streamlit --> FastAPI --> Retrieval
                                   |
                                   v
                              Ollama LLM
                                   |
                                   v
                            Generated Answer
```

## Tech Stack

- Python
- FAISS
- Sentence Transformers
- Ollama
- FastAPI
- Streamlit
- Docker
- Docker Compose
- Pytest
- GitHub Actions

## Requirements

- Docker Desktop
- Ollama installed locally
- A compatible Ollama model downloaded
- PDF documents to index

The default configuration uses the `qwen2.5:3b` model.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/CarlosAdolfoPeralta/asistente-documentacion.git
cd asistente-documentacion
```

### 2. Configure Ollama

Install Ollama and download the model:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before starting the application.

### 3. Prepare the documents

Place the PDF files you want to query in the `documents/` directory.

### 4. Build the vector index

Run the indexing script:

```bash
python crear_indice_rag.py
```

This extracts the document text, splits it into chunks, generates embeddings, and stores the resulting FAISS index and chunk data in `vector_store/`.

### 5. Configure the Hugging Face cache

Create a `.env` file in the project root:

```env
HF_CACHE_PATH=C:/Users/YourUser/.cache/huggingface
```

Replace the path with the Hugging Face cache directory on your machine.

### 6. Launch the application

Build and start the containers:

```bash
docker compose up --build
```

## Accessing the Application

- **Streamlit interface:** http://localhost:8501
- **FastAPI endpoint:** http://localhost:8000/preguntar
- **FastAPI documentation:** http://localhost:8000/docs

## API Usage

The application exposes a POST endpoint at `/preguntar`.

Example request:

```json
{
  "pregunta": "What are the main conclusions of the document?"
}
```

Example response:

```json
{
  "pregunta": "What are the main conclusions of the document?",
  "respuesta": "The document's main conclusions are..."
}
```

## Running Tests

Run the automated tests locally:

```bash
python -m pytest -v
```

GitHub Actions automatically runs Python syntax checks and tests on pushes and pull requests targeting `main`.

## Project Structure

```text
.
├── documents/
├── vector_store/
├── tests/
├── .github/
│   └── workflows/
├── crear_indice_rag.py
├── rag_engine.py
├── rag_api.py
├── streamlit_app.py
├── evaluacion_rag.py
├── Dockerfile
├── Dockerfile.streamlit
├── docker-compose.yml
└── requirements.txt
```

## Purpose

This project demonstrates the development of a functional local LLM application, combining document processing, vector retrieval, API development, a user interface, containerization, and automated testing.

It was designed as a practical implementation of a RAG-based application without relying on hosted LLM APIs.

## License

This project is available for educational and portfolio purposes.
