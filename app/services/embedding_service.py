from langchain_openai import OpenAIEmbeddings

from app.config import EMBEDDING_MODEL, OPENAI_API_KEY

# Module-level reusable embeddings instance
embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)


def get_embedding_model():
    """Return the shared OpenAI embeddings model instance."""
    return embeddings


def embed_chunks(texts: list[str]) -> list[list[float]]:
    """Embed a list of text chunks."""
    return embeddings.embed_documents(texts)


def embed_query(query: str) -> list[float]:
    """Embed a user query."""
    return embeddings.embed_query(query)
