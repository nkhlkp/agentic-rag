import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- NEW IMPORTS FOR RERANKING ---
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain.retrievers import ContextualCompressionRetriever

# 1. Configuration & API Keys
if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("Set GOOGLE_API_KEY in your environment before running this script.")

def format_docs(docs):
    formatted_context = ""
    for idx, doc in enumerate(docs):
        url = doc.metadata.get("url", "No URL available")
        source = doc.metadata.get("source", "Unknown")
        formatted_context += f"--- Chunk {idx+1} (Source: {source} | URL: {url}) ---\n{doc.page_content}\n\n"
    return formatted_context

def main():
    print("ðŸ§  Initializing Agentic RAG Pipeline with Cross-Encoder...")

    # 2. Modern BGE Embeddings (Fixes the Deprecation Warning)
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={
            "prompt": "Represent this sentence for searching relevant passages: ",
            "normalize_embeddings": True
        }
    )
    
    client = QdrantClient(path="./local_qdrant_db")
    vector_store = QdrantVectorStore(
        client=client, 
        collection_name="kgp_knowledge_base", 
        embedding=embeddings,
        content_payload_key="text"  # <--- THIS IS THE FIX
    )
    
    # 3. Two-Stage Retrieval Strategy
    # Fetch top 15 from Qdrant, then let the Cross-Encoder pick the best 6
    base_retriever = vector_store.as_retriever(search_kwargs={"k": 15})
    
    cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=6)
    
    # Combine them into a single LangChain retriever
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=base_retriever
    )

    # 4. Initialize Gemini
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

    # 5. Craft the Prompt
    template = """
    You are a highly knowledgeable campus assistant for IIT Kharagpur. 
    Use the following pieces of retrieved context to answer the user's question. 
    
    CRITICAL INSTRUCTIONS:
    - Base your answer STRICTLY on the context provided. Do not invent information.
    - If you don't know the answer based on the context, say "I don't have enough information."
    - You MUST include inline citations to the sources you use, formatted as a markdown link using the provided URLs.

    Context:
    {context}

    User Question: {question}

    Detailed Answer:
    """
    prompt = ChatPromptTemplate.from_template(template)

    # 6. Build the LCEL Chain
    rag_chain = (
        {"context": compression_retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 7. Test the Pipeline with Debugging
    test_question = "What is the history behind the Illumination tradition?"
    
    print("\nðŸ•µï¸ DEBUG: What is the Cross-Encoder sending to Gemini?")
    print("=" * 50)
    retrieved_docs = compression_retriever.invoke(test_question)
    print(format_docs(retrieved_docs))
    print("=" * 50)

    print(f"\nðŸ’¬ Asking Gemini: '{test_question}'\n")
    print("-" * 50)
    
    for chunk in rag_chain.stream(test_question):
        print(chunk, end="", flush=True)
    
    print("\n" + "-" * 50)

if __name__ == "__main__":
    main()
