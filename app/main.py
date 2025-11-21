import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.models.schemas import IndexResponse, QueryRequest, QueryResponse
from app.services.llm_service import generate_response
from app.services.pdf_processor import chunk_text, read_pdf
from app.services.vector_store import ingest_chunks, similarity_search

app = FastAPI()


@app.post("/index", response_model=IndexResponse)
async def index_pdf(file: UploadFile = File(...)):
    """Index PDF file: read, chunk, embed, and store in Qdrant."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File must be a PDF")

    tmp_file_path = None
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name

        # Read PDF content
        text = read_pdf(tmp_file_path)

        if not text or not text.strip():
            raise HTTPException(
                status_code=400, detail="PDF appears to be empty or could not be read"
            )

        # Chunk the text
        chunks = chunk_text(text)

        if not chunks:
            raise HTTPException(
                status_code=400, detail="No text chunks could be created from the PDF"
            )

        # Ingest chunks into Qdrant
        ingest_chunks(chunks)

        # Clean up temporary file
        os.unlink(tmp_file_path)

        return IndexResponse(message="PDF indexed successfully", chunks_ingested=len(chunks))
    except Exception as e:
        if tmp_file_path and os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query the indexed documents using RAG."""
    try:
        # Perform similarity search
        results = similarity_search(request.question, k=4)

        # Combine retrieved documents into context
        context = "\n\n".join([doc.page_content for doc in results])

        # Generate response using LLM
        answer = generate_response(context, request.question)

        return QueryResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")
