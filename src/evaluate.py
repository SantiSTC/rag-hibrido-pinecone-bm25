import json
from rag_system import RAGSystem

def evaluate(golden_set_ruta: str, chunks_ruta: str):
    with open(golden_set_ruta, "r", encoding="utf-8") as file:
        datos = json.load(file)

    rag = RAGSystem(chunks_ruta)

    recall_acum = 0
    precision_acum = 0

    for dato in datos:
        respuesta = rag.search_query(dato["pregunta"])

        if respuesta:
            print(f"Pregunta: {dato["pregunta"]}")
            print(f"Source esperado: {dato["documento_id_esperado"]}")

            sources = []
            
            for doc in respuesta:
                sources.append(doc.metadata["source"])


            if dato["documento_id_esperado"] in sources:
                recall_acum += 1
            
            precision_acum += sources.count(dato["documento_id_esperado"]) / len(sources)

    average_recall = recall_acum / len(datos) 
    average_precision = precision_acum / len(datos)

    print("--- RESULTADOS ---")
    print(f"Preguntas evaluadas: {len(datos)}")
    print(f"Recall@{len(sources)}: {average_recall:.2f}")
    print(f"Precision@{len(sources)}: {average_precision:.2f}")


if __name__ == "__main__":
    evaluate("golden_set.json", "chunks.json")