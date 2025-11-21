# RAG System with Qdrant

A Python-based Retrieval-Augmented Generation (RAG) system using FastAPI, LangChain, Qdrant vector database, and OpenAI embeddings/LLM.

## Features

- PDF document indexing with automatic chunking and embedding
- Vector-based similarity search using Qdrant
- RAG-based question answering using OpenAI GPT models
- RESTful API with FastAPI

## Prerequisites

- Python 3.8+
- Docker and Docker Compose
- OpenAI API key

## Setup Instructions

### 1. Clone the repository

```bash
git clone <repository-url>
cd langchian_RAG
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=your_openai_api_key_here
QDRANT_URL=http://localhost:6333
```

### 5. Start Qdrant using Docker

```bash
docker-compose up -d
```

Verify Qdrant is running:

```bash
docker ps
```

You should see the `qdrant` container running on ports 6333 and 6334.

### 6. Run the FastAPI application

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

API documentation (Swagger UI) will be available at `http://localhost:8000/docs`

## Docker Commands

### Start Qdrant

```bash
docker-compose up -d
```

### Stop Qdrant

```bash
docker-compose stop
```

### Stop and remove Qdrant container

```bash
docker-compose down
```

### View Qdrant logs

```bash
docker-compose logs -f qdrant
```

### Check Qdrant status

```bash
docker ps --filter "name=qdrant"
```

## API Usage Examples

### 1. Index a PDF Document

**Endpoint:** `POST /index`

**Request:**
```bash
curl -X POST "http://localhost:8000/index" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/your/document.pdf"
```

**Response:**
```json
{
  "message": "PDF indexed successfully",
  "chunks_ingested": 15
}
```

**Using Python requests:**
```python
import requests

url = "http://localhost:8000/index"
files = {"file": open("document.pdf", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

### 2. Query the Indexed Documents

**Endpoint:** `POST /query`

**Request:**
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the document?"}'
```

**Response:**
```json
{
  "answer": "The main topic of the document is..."
}
```

**Using Python requests:**
```python
import requests

url = "http://localhost:8000/query"
data = {"question": "What is the main topic of the document?"}
response = requests.post(url, json=data)
print(response.json())
```

### 3. Using Swagger UI

Navigate to `http://localhost:8000/docs` in your browser to interact with the API using the interactive Swagger UI.

## Environment Variables

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `OPENAI_API_KEY` | Your OpenAI API key | Yes | - |
| `QDRANT_URL` | Qdrant server URL | No | `http://localhost:6333` |

## Project Structure

```
langchian_RAG/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application
│   ├── config.py               # Configuration management
│   ├── services/
│   │   ├── pdf_processor.py   # PDF reading and chunking
│   │   ├── embedding_service.py # OpenAI embedding service
│   │   ├── vector_store.py     # Qdrant vector database operations
│   │   └── llm_service.py      # OpenAI LLM service
│   └── models/
│       └── schemas.py          # Pydantic models for API
├── docker-compose.yml          # Qdrant Docker setup
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variables template
└── README.md                  # This file
```

## Configuration

The system uses the following default configurations (defined in `app/config.py`):

- **Chunk Size:** 1000 characters
- **Chunk Overlap:** 200 characters
- **Embedding Model:** `text-embedding-3-small`
- **LLM Model:** `gpt-4o-mini`
- **Similarity Search:** Top 4 results (k=4)

## Troubleshooting

### Qdrant connection error

Ensure Qdrant is running:
```bash
docker-compose ps
```

If not running, start it:
```bash
docker-compose up -d
```

### OpenAI API errors

Verify your `OPENAI_API_KEY` is set correctly in `.env` file:
```bash
cat .env
```

### Port already in use

If port 8000 is already in use, run the FastAPI app on a different port:
```bash
uvicorn app.main:app --reload --port 8001
```

## License

[Add your license here]

