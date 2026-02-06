"""
Index (vectorize) ticket CSV splits into ChromaDB. Run once (or when data changes).
Reads from data/; creates ChromaDB in data/db/ (chroma_db_part_1 .. chroma_db_part_6).
"""
import os
import json
import pandas as pd
import chromadb
import boto3
from typing import List
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

DATA_DIR = "data"
DB_DIR = os.path.join(DATA_DIR, "db")
N_SPLITS = 7
DB_PREFIX = "chroma_db_part"
COLLECTION_NAME = "tickets"
CSV_PREFIX = "aa_dataset-tickets-en-only"
BATCH_SIZE = 256
MAX_WORKERS = 15  # Parallel embedding requests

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
    """One searchable document per ticket: subject + body + answer."""
    parts = [
        str(row.get("subject", "") or ""),
        str(row.get("body", "") or ""),
        str(row.get("answer", "") or ""),
    ]
    return "\n\n".join(p for p in parts if p.strip())


def index_one_split(part_num: int):
    """Load one split CSV into its ChromaDB. Overwrites existing collection data if re-run."""
    csv_path = os.path.join(DATA_DIR, f"{CSV_PREFIX}-part-{part_num}-of-{N_SPLITS}.csv")
    db_path = os.path.join(DB_DIR, f"{DB_PREFIX}_{part_num}")

    if not os.path.isfile(csv_path):
        print(f"  Skip part {part_num}: {csv_path} not found")
        return

    os.makedirs(DB_DIR, exist_ok=True)
    df = pd.read_csv(csv_path)
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=EF,
        metadata={"hnsw:space": "cosine"},
    )

    n = len(df)
    print(f"  Part {part_num}: Processing {n:,} records...")
    
    # Progress bar for batches
    num_batches = (n + BATCH_SIZE - 1) // BATCH_SIZE
    with tqdm(total=n, desc=f"    Part {part_num}", unit="docs", ncols=100) as pbar:
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            batch = df.iloc[start:end]
            ids = [f"part{part_num}_row{i}" for i in range(start, end)]
            documents = [build_document(batch.iloc[i]) for i in range(len(batch))]
            metadatas = [sanitize_metadata(batch.iloc[i]) for i in range(len(batch))]
            collection.add(ids=ids, documents=documents, metadatas=metadatas)
            pbar.update(end - start)
    
    print(f"  ✓ Part {part_num}: {n:,} records indexed -> {db_path}/")


def main():
    print("Indexing CSV splits into ChromaDB with Bedrock Titan Embeddings...\n")
    print(f"Processing {N_SPLITS} CSV files with batch size {BATCH_SIZE}\n")
    
    for i in range(1, N_SPLITS + 1):
        print(f"\n[{i}/{N_SPLITS}] Starting part {i}...")
        index_one_split(i)
    
    print("\n" + "="*60)
    print("✓ Indexing complete! Use query_data.py to query.")
    print("="*60)


if __name__ == "__main__":
    main()
