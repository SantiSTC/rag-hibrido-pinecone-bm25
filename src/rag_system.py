import re
import json
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_pinecone import PineconeVectorStore
from langchain_classic.retrievers import EnsembleRetriever
from embeddings import create_embeddings
from config import (
    TOP_K, 
    INDEX_NAME,
    NAMESPACE
)

def clean_uppercase_and_puntuaction(text: str):
    text = re.sub(r"[^\w\s]", " ", text)
    return text.lower().split()

def load_chunks(ruta: str):
    data_json = []
    docs = []

    with open(ruta, "r", encoding="utf-8") as file:
        data_json = json.load(file)

    for item in data_json:
        docs.append(Document(
            page_content=item["text"],
            metadata=item["metadata"]
        ))

    return docs

def retriever_bm25(ruta: str):
    result = BM25Retriever.from_documents(
        load_chunks(ruta), 
        k=TOP_K, 
        preprocess_func=clean_uppercase_and_puntuaction
    )

    return result

def retriever_vectorial():
    vector_store = PineconeVectorStore(
        index_name=INDEX_NAME, 
        embedding=create_embeddings(), 
        namespace=NAMESPACE
    )

    return vector_store.as_retriever(search_kwargs={"k": TOP_K})

def ensemble_retrievers(ruta: str):
    return EnsembleRetriever(
        retrievers=[retriever_bm25(ruta), retriever_vectorial()],
        weights=[0.3, 0.7]
    )
    
class RAGSystem:
    def __init__(self, ruta_chunks_json: str):
        self.retriever = ensemble_retrievers(ruta_chunks_json)

    def search_query(self, query: str):
        return self.retriever.invoke(query)[:TOP_K]

if __name__ == "__main__":
    rag = RAGSystem("chunks.json")
    results = rag.search_query("Cuando se puede solicitar la intervencion del var en un partido?")

    for doc in results:
        print(f"Source: {doc.metadata['source']}")
        print(f"Page: {doc.metadata['page']}")
        print(f"Content: {doc.page_content[:100]}")