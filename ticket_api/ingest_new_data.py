"""
Script to ingest the new more_tickets.csv into a new ChromaDB part (part 7).
"""
import os
import json
import pandas as pd
import chromadb
import boto3
from typing import List
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data"
DB_DIR = os.path.join(DATA_DIR, "db")
COLLECTION_NAME = "tickets"
CSV_PATH = os.path.join(DATA_DIR, "more_tickets.csv")
PART_NUM = 7
DB_PATH = os.path.join(DB_DIR, f"chroma_db_part_{PART_NUM}")
BATCH_SIZE = 256
MAX_WORKERS = 15

# AWS Bedrock configuration
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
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


def sanitize_metadata(row):
    """Chroma metadata: str, int, float, bool only; skip NaN/empty."""
    meta = {}
    for k, v in row.items():
        if pd.isna(v) or v == "":
            continue
        if isinstance(v, (str, int, float, bool)):
            meta[k] = v
        else:
            meta[k] = str(v)
    return meta


def build_document(row):
    """One searchable document per ticket. Supports original and more_tickets.csv formats."""
    # Try original format and more_tickets format
    subject = row.get("subject") or row.get("inc_short_description") or row.get("short_description") or ""
    body = row.get("body") or ""
    if not body:
        # Construct body from more_tickets.csv columns if original body is missing
        body_parts = []
        for col in ["inc_business_service", "inc_category", "inc_assignment_group", "inc_priority"]:
            if row.get(col):
                body_parts.append(f"{col}: {row[col]}")
        body = "\n".join(body_parts)
    
    answer = row.get("answer") or row.get("inc_close_notes") or ""
    
    parts = [str(subject), str(body), str(answer)]
    return "\n\n".join(p for p in parts if p.strip())


def main():
    if not os.path.isfile(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.")
        return

    print(f"Ingesting {CSV_PATH} into {DB_PATH}...")
    os.makedirs(DB_DIR, exist_ok=True)
    
    try:
        df = pd.read_csv(CSV_PATH, encoding='utf-8-sig')
    except UnicodeDecodeError:
        print("  UTF-8 decoding failed, trying latin1...")
        df = pd.read_csv(CSV_PATH, encoding='latin1')
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=EF,
        metadata={"hnsw:space": "cosine"},
    )

    n = len(df)
    print(f"Processing {n:,} records...")
    
    with tqdm(total=n, desc="Ingesting", unit="docs", ncols=100) as pbar:
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            batch = df.iloc[start:end]
            
            raw_docs = []
            raw_metas = []
            raw_ids = []
            
            for i in range(len(batch)):
                doc = build_document(batch.iloc[i])
                if doc.strip():
                    raw_docs.append(doc)
                    raw_metas.append(sanitize_metadata(batch.iloc[i]))
                    raw_ids.append(f"part{PART_NUM}_row{start + i}")
            
            if raw_docs:
                collection.add(ids=raw_ids, documents=raw_docs, metadatas=raw_metas)
            
            pbar.update(end - start)
    
    print(f"\n✓ Ingestion complete! {n:,} records indexed -> {DB_PATH}/")


if __name__ == "__main__":
    main()
