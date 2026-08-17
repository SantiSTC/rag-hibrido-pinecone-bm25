import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("INDEX_NAME")

if not PINECONE_API_KEY:
    raise ValueError("Falta el valor de PINECONE_API_KEY en el archivo .env")

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DIMENSION = 384
NAMESPACE = "PREENTREGA_CLASE_4"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5
CLOUD = "aws"
REGION = "us-east-1"
DATA_DIR = "data"
CHUNKS_FILE = "chunks.json"
