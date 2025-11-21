from pydantic import BaseModel


class IndexRequest(BaseModel):
    """Request model for PDF file upload (Note: FastAPI uses UploadFile directly in endpoints)."""

    pass


class QueryRequest(BaseModel):
    """Request model for user question."""

    question: str


class QueryResponse(BaseModel):
    """Response model for LLM answer."""

    answer: str


class IndexResponse(BaseModel):
    """Response model for PDF indexing."""

    message: str
    chunks_ingested: int
