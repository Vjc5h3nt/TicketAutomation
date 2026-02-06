"""
FastAPI: query parameter ticket (required).
Uses query_data.py for ChromaDB + Bedrock Claude.
"""
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query

from query_data import query_all_splits, answer_with_bedrock, TOP_K_PER_CHUNK

load_dotenv()

app = FastAPI(title="Ticket RAG API", version="1.0.0")


@app.get("/query")
def query_tickets(
    ticket: str = Query(..., min_length=1, description="Ticket question"),
):
    """
    Query ticket knowledge base and get Bedrock Claude answer.
    Query param: ticket (required).
    """
    ticket = ticket.strip()
    if not ticket:
        raise HTTPException(status_code=400, detail="ticket must be non-empty")

    chunks_raw = query_all_splits(ticket, n_per_chunk=TOP_K_PER_CHUNK, max_total=None)
    if not chunks_raw:
        raise HTTPException(status_code=503, detail="No results. Run index_data.py first (data/db/).")

    answer = None
    try:
        # Use top 10 globally most relevant chunks for the LLM answer synthesis to improve speed
        # while keeping all chunks available for the citations/UI.
        llm_context_chunks = chunks_raw[:10]
        answer = answer_with_bedrock(ticket, llm_context_chunks)
    except Exception as e:
        err = str(e)
        # Handle Bedrock-specific errors
        if "throttling" in err.lower() or "rate" in err.lower():
            raise HTTPException(status_code=429, detail=f"Bedrock rate limit: {err}")
        raise HTTPException(status_code=502, detail=f"Bedrock error: {err}")

    chunks_out = [
        {"chunk_id": r["chunk_id"], "distance": r.get("distance"), "metadata": r.get("metadata") or {}, "document": (r.get("document") or "")[:500]}
        for r in chunks_raw
    ]
    return {"ticket": ticket, "chunks": chunks_out, "answer": answer}


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8001))
    uvicorn.run(app, host=host, port=port)
