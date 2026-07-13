import json
import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def main():
    # 1. Configuration
    INPUT_FILE = "final_unified_corpus.jsonl"
    DB_PATH = "./local_qdrant_db"
    COLLECTION_NAME = "kgp_knowledge_base"
    
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: {INPUT_FILE} not found! Please make sure your corpus file is in this directory.")
        return

    # 2. Initialize BGE-Small (Runs smoothly on CPU)
    print("Loading BGE Embedding Model (downloading if running for the first time)...")
    model = SentenceTransformer('BAAI/bge-small-en-v1.5')
    vector_size = model.get_sentence_embedding_dimension() # 384 dimensions

    # 3. Initialize Persistent Qdrant Client (Saves to disk)
    print(f"Initializing local Qdrant database at: {DB_PATH}")
    client = QdrantClient(path=DB_PATH) 

    # 4. Create Collection with Cosine Similarity
    if not client.collection_exists(COLLECTION_NAME):
        print(f"Creating collection '{COLLECTION_NAME}'...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists. Appending data...")

    # 5. Process and Embed Chunks
    points = []
    print("Reading and embedding text chunks...")
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()
        
        for i, line in enumerate(tqdm(lines, desc="Progress")):
            try:
                data = json.loads(line)
                text_content = data.get("text", "")
                metadata = data.get("metadata", {})
                
                if not text_content:
                    continue
                    
                # Generate the 384-dimensional vector embedding
                vector = model.encode(text_content).tolist()
                
                # Format into a Qdrant Point
                point = PointStruct(
                    id=i,  # Unique integer ID
                    vector=vector,
                    payload={
                        "chunk_id": data.get("chunk_id", f"chk_{i}"),
                        "text": text_content,
                        "source": metadata.get("source", "unknown"),
                        "url": metadata.get("url", ""),
                        "score": metadata.get("score", 0)
                    }
                )
                points.append(point)
                
            except Exception as e:
                print(f"\nSkipping malformed line at index {i}: {e}")
                continue

    # 6. Upload Points in Batches to avoid RAM spikes
    BATCH_SIZE = 64
    print(f"\nUploading {len(points)} vectors to local Qdrant...")
    
    client.upload_points(
        collection_name=COLLECTION_NAME,
        points=points,
        batch_size=BATCH_SIZE
    )

    print(f"✅ Success! Your local vector store is built and saved in '{DB_PATH}'.")

if __name__ == "__main__":
    main()