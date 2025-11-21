from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from app.config import LLM_MODEL, OPENAI_API_KEY

# Module-level reusable LLM instance
llm = ChatOpenAI(model=LLM_MODEL, openai_api_key=OPENAI_API_KEY)

# RAG prompt template
rag_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "Use the following context to answer the question. "
        "If you don't know the answer based on the context, say that you don't know.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    ),
)


def generate_response(context: str, question: str) -> str:
    """Generate response from context and question using LLM."""
    prompt = rag_prompt.format(context=context, question=question)
    response = llm.invoke(prompt)
    return response.content
