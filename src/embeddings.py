from langchain_huggingface import HuggingFaceEmbeddings
from config import EMBEDDING_MODEL

def create_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL, 
        encode_kwargs={"prompt": "passage: "}, 
        query_encode_kwargs={"prompt": "query: "}
    )