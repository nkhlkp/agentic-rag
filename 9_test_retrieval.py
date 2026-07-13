from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

def test_search(query_text, top_k=3):
    print(f"\n🔍 Query: '{query_text}'")
    print("-" * 50)
    
    # 1. Connect to the saved database
    client = QdrantClient(path="./local_qdrant_db")
    
    # 2. Load the model to vectorize the incoming query
    model = SentenceTransformer('BAAI/bge-small-en-v1.5')
    
    # BGE works best when queries are explicitly prefixed for retrieval
    instructional_query = f"Represent this sentence for searching relevant passages: {query_text}"
    query_vector = model.encode(instructional_query).tolist()
    
    # 3. Query Qdrant (Updated to the new API)
    results = client.query_points(
        collection_name="kgp_knowledge_base",
        query=query_vector,
        limit=top_k
    ).points
    
    # 4. Display what it found
    for idx, hit in enumerate(results):
        payload = hit.payload
        print(f"Match #{idx + 1} | Source: {payload['source'].upper()} | Score: {hit.score:.4f}")
        print(f"URL: {payload['url']}")
        print(f"Text Snippet:\n{payload['text'][:300]}...")
        print("-" * 50)

if __name__ == "__main__":
    test_search("illuminate or hall competitions architecture history")