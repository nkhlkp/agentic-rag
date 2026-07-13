import json
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse
from langchain_core.documents import Document
from tqdm import tqdm

def main():
    INPUT_FILE = "final_unified_corpus.jsonl"
    DB_PATH = "./qdrant_hybrid_final" 
    COLLECTION_NAME = "kgp_hybrid_knowledge_base" 
    
    print("🧠 Loading Dense Embedding Model (BGE-Small)...")
    dense_embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True}
    )
    
    print("🔍 Loading Sparse Embedding Model (SPLADE/BM25)...")
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

    print("Reading corpus and formatting for LangChain...")
    docs = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f.readlines(), desc="Parsing JSONL")):
            try:
                data = json.loads(line)
                text = data.get("text", "")
                if not text: continue
                
                doc = Document(
                    page_content=text,
                    metadata={
                        "chunk_id": data.get("chunk_id", f"chk_{i}"),
                        "source": data.get("metadata", {}).get("source", "unknown"),
                        "url": data.get("metadata", {}).get("url", ""),
                        "score": data.get("metadata", {}).get("score", 0)
                    }
                )
                docs.append(doc)
            except Exception:
                continue

    # --- THE PROGRESS BAR FIX ---
    BATCH_SIZE = 64
    total_chunks = len(docs)
    
    print(f"\n⚡ Generating Hybrid Vectors for {total_chunks} chunks in batches of {BATCH_SIZE}...")
    
    # 1. Initialize the database using the very first batch
    first_batch = docs[:BATCH_SIZE]
    vector_store = QdrantVectorStore.from_documents(
        first_batch,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        path=DB_PATH,                 
        collection_name=COLLECTION_NAME,
        retrieval_mode="hybrid"
    )
    
    # 2. Loop through the remaining batches with a progress bar!
    for i in tqdm(range(BATCH_SIZE, total_chunks, BATCH_SIZE), desc="Embedding & Uploading"):
        batch = docs[i : i + BATCH_SIZE]
        vector_store.add_documents(batch)
        
    print(f"\n✅ Success! Hybrid database built and saved to {DB_PATH}")

if __name__ == "__main__":
    main()