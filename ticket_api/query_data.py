"""
Query ChromaDB only (no indexing). Use after index_data.py has been run once.
Queries all 7 DBs in parallel, top 5 per chunk; answers with Bedrock Claude. All LLM code here.
"""
import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import chromadb
import boto3
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data"
DB_DIR = os.path.join(DATA_DIR, "db")
N_SPLITS = 7
DB_PREFIX = "chroma_db_part"
COLLECTION_NAME = "tickets"
TOP_K_PER_CHUNK = 5
MAX_WORKERS = 15  # Parallel embedding requests

# AWS Bedrock configuration
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-3-5-sonnet-20241022-v2:0")
BEDROCK_EMBEDDING_MODEL_ID = os.getenv("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")

# Initialize Bedrock client
bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION
)


def _get_single_embedding(text: str) -> List[float]:
    """Get embedding for a single text (used in parallel)."""
    body = json.dumps({"inputText": text})
    response = bedrock_runtime.invoke_model(
        modelId=BEDROCK_EMBEDDING_MODEL_ID,
        body=body,
        contentType="application/json",
        accept="application/json"
    )
    response_body = json.loads(response["body"].read())
    return response_body["embedding"]


class BedrockEmbeddingFunction:
    """Custom embedding function for ChromaDB using AWS Bedrock Titan Embeddings with parallel processing."""
    
    def __call__(self, input: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts using Bedrock with parallel requests."""
        return self.embed_documents(input)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Standard method for embedding multiple documents."""
        embeddings = [None] * len(texts)  # Pre-allocate to maintain order
        
        # Process embeddings in parallel
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Submit all tasks
            future_to_index = {
                executor.submit(_get_single_embedding, text): i 
                for i, text in enumerate(texts)
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                embeddings[index] = future.result()
        
        return embeddings

    def embed_query(self, input: str) -> List[float]:
        """Standard method for embedding a single query."""
        if isinstance(input, list):
            return self.embed_documents(input)
        return _get_single_embedding(input)
    
    def name(self) -> str:
        """Return the name of this embedding function for ChromaDB."""
        return "bedrock_titan_embeddings"


EF = BedrockEmbeddingFunction()


def _bedrock_generate(
    prompt: str,
    *,
    model: str = BEDROCK_MODEL_ID,
    system_instruction: str | None = None,
    temperature: float = 0.3,
) -> str:
    """Call Bedrock Claude LLM and return generated text. All LLM code in this file."""
    # Prepare messages for Claude
    messages = [{"role": "user", "content": prompt}]
    
    # Build request body for Claude
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 2048,
        "temperature": temperature,
        "messages": messages
    }
    
    if system_instruction:
        body["system"] = system_instruction
    
    response = bedrock_runtime.invoke_model(
        modelId=model,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )
    
    response_body = json.loads(response["body"].read())
    return response_body["content"][0]["text"]


def _query_one_chunk(args):
    """Query a single ChromaDB; returns list of results for that chunk."""
    chunk_id, query_text, n_per_chunk = args
    path = os.path.join(DB_DIR, f"{DB_PREFIX}_{chunk_id}")
    if not os.path.isdir(path):
        return []
    client = chromadb.PersistentClient(path=path)
    coll = client.get_collection(COLLECTION_NAME, embedding_function=EF)
    r = coll.query(query_texts=[query_text], n_results=n_per_chunk)
    chunk_results = []
    for j, doc in enumerate(r["documents"][0]):
        chunk_results.append({
            "document": doc,
            "metadata": r["metadatas"][0][j] if r["metadatas"] else {},
            "distance": r["distances"][0][j] if r.get("distances") else None,
            "chunk_id": chunk_id,
        })
    return chunk_results


def query_all_splits(query_text: str, n_per_chunk: int = TOP_K_PER_CHUNK, max_total: int | None = None):
    """Query all ChromaDB splits in parallel; top n_per_chunk from each, merge by distance."""
    chunk_ids = [i for i in range(1, N_SPLITS + 1) if os.path.isdir(os.path.join(DB_DIR, f"{DB_PREFIX}_{i}"))]
    if not chunk_ids:
        return []

    all_results = []
    with ThreadPoolExecutor(max_workers=len(chunk_ids)) as executor:
        futures = {
            executor.submit(_query_one_chunk, (i, query_text, n_per_chunk)): i
            for i in chunk_ids
        }
        for future in as_completed(futures):
            chunk_results = future.result()
            all_results.extend(chunk_results)

    all_results.sort(key=lambda x: x["distance"] or float("inf"))
    if max_total is not None:
        all_results = all_results[:max_total]
    return all_results


def print_chunk_results(results: list, doc_preview_len: int = 400):
    """Print each retrieved chunk: chunk_id, distance, metadata, document preview."""
    print(f"\n{'='*60}\nRetrieved {len(results)} chunks (top {TOP_K_PER_CHUNK} per DB × {N_SPLITS} DBs)\n{'='*60}")
    for i, r in enumerate(results, 1):
        dist = r.get("distance")
        dist_str = f"{dist:.4f}" if dist is not None else "N/A"
        meta = r.get("metadata") or {}
        meta_str = ", ".join(f"{k}={v}" for k, v in list(meta.items())[:5])
        doc = (r.get("document") or "")[:doc_preview_len]
        if len(r.get("document") or "") > doc_preview_len:
            doc += "..."
        print(f"\n--- Chunk {i} (DB part {r.get('chunk_id', '?')}, distance={dist_str}) ---")
        if meta_str:
            print(f"  Metadata: {meta_str}")
        print(f"  Document preview:\n  {doc.replace(chr(10), chr(10) + '  ')}")
    print(f"\n{'='*60}\n")


def answer_with_bedrock(
    query: str,
    context_docs: list,
    model: str = BEDROCK_MODEL_ID,
) -> str:
    """Build RAG prompt and get answer from Bedrock Claude. All LLM code in this file."""
    context = "\n\n---\n\n".join(d["document"] for d in context_docs)
    system = (
        "You are a helpful support assistant. The context provided below consists of HISTORICAL tickets and past resolutions from a knowledge base. "
        "When answering, you MUST treat this information as past data and old references only. "
        "STRICTLY stick to the provided context. Do NOT be creative and do NOT assume that these past resolutions apply to the current active issue. "
        "Your response for any technical issue should follow this specific structure: "
        "'Based on the historic data knowledgebase, the issue was fixed by - [summarized resolution from context]. "
        "Can you check this active issue and fix it by referring to the old resolution reference?'"
        "\nIf the context does not contain enough information to provide a resolution reference, say so briefly."
    )
    prompt = f"Context from knowledge base:\n\n{context}\n\nQuestion: {query}"
    return _bedrock_generate(
        prompt,
        model=model,
        system_instruction=system,
        temperature=0.3,
    )


def main():
    import sys
    argv = sys.argv[1:]
    chunks_only = "--chunks-only" in argv or "-c" in argv
    if chunks_only:
        argv = [a for a in argv if a not in ("--chunks-only", "-c")]
    query = " ".join(argv) if argv else "How do I fix VPN connection issues?"
    print("Query:", query)
    print("\nQuerying ChromaDB (parallel, top 3 per chunk)...")
    results = query_all_splits(query, n_per_chunk=TOP_K_PER_CHUNK, max_total=None)
    if not results:
        print("No results. Run index_data.py first to create data/db/chroma_db_part_1..6.")
        sys.exit(1)
    print_chunk_results(results)
    if chunks_only:
        print("(Chunks only; omit --chunks-only to get Bedrock answer.)")
        return
    print("Asking Bedrock Claude...")
    answer = answer_with_bedrock(query, results)
    print("\nAnswer:\n", answer)


if __name__ == "__main__":
    main()
