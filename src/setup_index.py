import time
from pinecone import Pinecone, ServerlessSpec
from config import (
    PINECONE_API_KEY,
    INDEX_NAME,
    EMBEDDING_DIMENSION,
    CLOUD,
    REGION
)


def setup_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)

    if pc.has_index(INDEX_NAME):
        print(f"Index {INDEX_NAME} already exists")
    else:
        pc.create_index(
            name=INDEX_NAME, 
            dimension=EMBEDDING_DIMENSION, 
            metric="cosine", 
            spec=ServerlessSpec(cloud=CLOUD, region=REGION)
        )

        while not pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(1)

    index_desc = pc.describe_index(INDEX_NAME)
    print(f"Index: {index_desc.name} - Dimension: {index_desc.dimension}")
    print(f"Total vector count: {pc.Index(INDEX_NAME).describe_index_stats()['total_vector_count']}")
    print(f"Namespaces: {pc.Index(INDEX_NAME).describe_index_stats()['namespaces']}")

if __name__ == "__main__":
    setup_index()