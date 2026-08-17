import os
import re
import json
from transformers import AutoTokenizer
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from embeddings import create_embeddings
from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    INDEX_NAME,
    NAMESPACE
)

ARCHIVOS = [
    ("copa_libertadores.md", "torneos"),
    ("formaciones_tacticas.pdf", "tacticas"),
    ("mundiales_argentina.json", "selecciones"),
    ("regla_fuera_de_juego.md", "reglamento"),
    ("var_videoarbitraje.pdf", "reglamento"),
]

tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

def read_md_file(ruta: str, category: str):
    with open(ruta, "r", encoding="utf-8") as file:
        return [Document(
            page_content=file.read(), 
            metadata={"source": os.path.basename(ruta), "categoria": category, "page": 1}
            )
        ]

def read_pdf_file(ruta: str, category: str):
    docs = PyPDFLoader(ruta).load()

    for doc in docs:
        page_aux = doc.metadata["page"] + 1
        doc.metadata = {
            "source": os.path.basename(ruta), 
            "categoria": category, 
            "page": page_aux
        }

    return docs

def read_json_file(ruta: str, category: str):
    with open(ruta, "r", encoding="utf-8") as file:
        datos = json.load(file)

    docs = []

    for i, seccion in enumerate(datos["secciones"], start=1):
        docs.append(
            Document(
                page_content=(seccion["subtitulo"] + " - " + seccion["contenido"]), 
                metadata={
                    "source": os.path.basename(ruta),
                    "categoria": category, 
                    "page": i
                }
            )
        )

    return docs

def load_documents(files):
    docs = []

    for nombre, categoria in files:
        ruta = os.path.join("data", nombre)
        if nombre.endswith(".md"):
            docs.extend(read_md_file(ruta=ruta, category=categoria))
        elif nombre.endswith(".pdf"):
            docs.extend(read_pdf_file(ruta=ruta, category=categoria))
        elif nombre.endswith(".json"):
            docs.extend(read_json_file(ruta=ruta, category=categoria))
    
    return docs

def clean_text(text:str):
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n+", "\n", text)
    text = text.strip()
    return text


def docs_chunking(files):
    docs = load_documents(files)

    for doc in docs:
        doc.page_content = clean_text(doc.page_content)

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    return splitter.split_documents(docs)

def process_and_upsert_data(chunks: []):
    embedding = create_embeddings()
    
    vector_store = PineconeVectorStore.from_documents(
        documents=chunks, 
        embedding=embedding, 
        index_name=INDEX_NAME, 
        namespace=NAMESPACE
    )

    return vector_store

def save_chunks(chunks_raw: []):
    data = []

    for chunk in chunks_raw:
        data.append({"text": chunk.page_content, "metadata": chunk.metadata})

    with open("chunks.json", "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    chunks = docs_chunking(ARCHIVOS)
    print(f"Chunks generados: {len(chunks)}")

    save_chunks(chunks)
    print("chunks.json guardado")

    print("Subiendo a Pinecone (puede tardar la primera vez)...")
    process_and_upsert_data(chunks)
    print("Listo")