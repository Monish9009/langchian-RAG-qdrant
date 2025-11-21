from langchain_community.vectorstores import Qdrant
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.config import QDRANT_URL
from app.services.embedding_service import embeddings


def _ensure_collection_exists(collection_name: str = "documents"):
    """Ensure Qdrant collection exists, create if it doesn't."""
    client = QdrantClient(url=QDRANT_URL)

    # Get embedding dimension
    test_embedding = embeddings.embed_query("test")
    vector_size = len(test_embedding)

    # Check if collection exists
    collections = client.get_collections().collections
    collection_names = [col.name for col in collections]

    if collection_name not in collection_names:
        # Create collection
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def get_vector_store(collection_name: str = "documents"):
    """Initialize Qdrant connection and create collection if not exists."""
    _ensure_collection_exists(collection_name)
    client = QdrantClient(url=QDRANT_URL)
    vector_store = Qdrant(client=client, collection_name=collection_name, embeddings=embeddings)
    return vector_store


def ingest_chunks(chunks: list[str], collection_name: str = "documents"):
    """Ingest text chunks with embeddings into Qdrant."""
    # Ensure collection exists
    _ensure_collection_exists(collection_name)

    # Create Qdrant client
    client = QdrantClient(url=QDRANT_URL)

    # Create vector store
    vector_store = Qdrant(client=client, collection_name=collection_name, embeddings=embeddings)

    # Add texts to the collection
    vector_store.add_texts(chunks)

    return vector_store


def similarity_search(query: str, k: int = 4, collection_name: str = "documents"):
    """Perform similarity search in Qdrant vector database."""
    client = QdrantClient(url=QDRANT_URL)

    # Embed the query
    query_embedding = embeddings.embed_query(query)

    # Perform search using Qdrant client query_points
    # Query can be a list of floats (vector) directly
    search_results = client.query_points(
        collection_name=collection_name, query=query_embedding, limit=k, with_payload=True
    )

    # Convert results to LangChain Document format
    documents = []
    for point in search_results.points:
        # Get the text content from payload
        text = point.payload.get("page_content", "")
        metadata = {k: v for k, v in point.payload.items() if k != "page_content"}
        documents.append(Document(page_content=text, metadata=metadata))

    return documents
