import os
import json
import time
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_neo4j import Neo4jGraph
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document
from tqdm import tqdm

def main():
    print("ðŸ•¸ï¸ Initializing GraphRAG Extraction Pipeline...")

    # 1. Credentials (Make sure these are correct!)
    required_settings = ("GOOGLE_API_KEY", "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD")
    missing_settings = [name for name in required_settings if not os.getenv(name)]
    if missing_settings:
        raise RuntimeError(f"Set the required environment variables: {', '.join(missing_settings)}")

    NEO4J_URI = os.environ["NEO4J_URI"]
    NEO4J_USERNAME = os.environ["NEO4J_USERNAME"]
    NEO4J_PASSWORD = os.environ["NEO4J_PASSWORD"]

    # 2. Connect to Neo4j Cloud (Defaults automatically to your graph data)
    print("Connecting to Neo4j AuraDB...")
    graph = Neo4jGraph(
        url=NEO4J_URI, 
        username=NEO4J_USERNAME, 
        password=NEO4J_PASSWORD
    )

    # 3. Setup the LLM Graph Transformer
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    llm_transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=["Hall", "Event", "Society", "Location", "Person", "Competition"],
        allowed_relationships=["ORGANIZES", "PARTICIPATES_IN", "LOCATED_IN", "FOUNDED", "RELATED_TO"]
    )

    # 4. Load a Sample of Data 
    print("Loading a subset of MetaKGP data for graph extraction...")
    INPUT_FILE = "final_unified_corpus.jsonl"
    docs = []
    
    with open(INPUT_FILE, "r", encoding="utf-8-sig") as f:
        for line in f:
            data = json.loads(line)
            source = data.get("metadata", {}).get("source", "")
            text = data.get("text", "")
            
            if source.lower() == "metakgp" and len(text) > 100:
                doc = Document(page_content=text)
                docs.append(doc)
                
            if len(docs) >= 15: 
                break

    # 5. Extract the Graph (Safe for Free Tier)
    print(f"ðŸ¤– Asking Gemini 2.5 Flash to extract entities from {len(docs)} documents...")
    print("â³ Running with rate-limit delays (this will take a few minutes)...")
    
    graph_documents = []
    for i, doc in enumerate(tqdm(docs, desc="Extracting Graph Nodes")):
        try:
            result = llm_transformer.convert_to_graph_documents([doc])
            graph_documents.extend(result)
            time.sleep(8) 
        except Exception as e:
            print(f"\nâš ï¸ Skipped chunk {i} due to API error: {e}")
            time.sleep(10) 
            continue
    
    print(f"âœ… Extracted {len(graph_documents)} graph documents. Pushing to Neo4j Cloud...")

    # 6. Push to Neo4j
    graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source=True)
    print("ðŸŽ‰ Success! Your campus Knowledge Graph is live in the cloud.")

if __name__ == "__main__":
    main()