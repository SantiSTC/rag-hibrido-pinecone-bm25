# Sistema RAG escalable con Pinecone + Recuperador Híbrido

Pre-entrega 4 — AI Engineering.

Módulo de recuperación escalable sobre un corpus de documentos técnicos de fútbol
en español (5 documentos, 3 formatos: Markdown, PDF y JSON). Implementa el flujo
completo de un sistema RAG en la nube: ingesta a Pinecone Serverless, recuperación
híbrida (BM25 léxico + búsqueda vectorial) y evaluación con Precision@k y Recall@k.

---

## Resultados de la evaluación

Sobre un golden set de 5 preguntas, una por cada documento del corpus:

```
--- RESULTADOS ---
Preguntas evaluadas: 5
Recall@5:    1.00
Precision@5: 0.52
```

**Recall@5 = 1.00** — en las 5 preguntas el documento correcto apareció entre los
5 chunks recuperados. El sistema no falla en encontrar la información.

**Precision@5 = 0.52** — en promedio, 2.6 de los 5 chunks devueltos provienen del
documento esperado. El resto es relleno: ambos retrievers están configurados con
`k=5` y devuelven siempre 5 resultados, haya o no 5 chunks relevantes. Con un
corpus de 5 documentos, para varias preguntas directamente no existen 5 chunks del
documento correcto, así que el techo teórico de esta métrica está por debajo de 1.

---

## Estructura del proyecto

```
ej_op_2/
├── data/                       # corpus (2 .md, 2 .pdf, 1 .json)
├── src/
│   ├── config.py               # constantes y carga del .env
│   ├── setup_index.py          # crea el índice Serverless si no existe
│   ├── embeddings.py           # modelo de embeddings compartido
│   ├── ingest.py               # pipeline de ingesta
│   ├── rag_system.py           # recuperador híbrido (clase RAGSystem)
│   └── evaluate.py             # métricas Precision@5 y Recall@5
├── golden_set.json             # benchmark de 5 preguntas
├── chunks.json                 # generado por ingest.py (necesario para BM25)
├── requirements.txt
└── .env                        # no versionado
```

**Todos los scripts se ejecutan desde la raíz del proyecto**, no desde `src/`:

```
python src/ingest.py
```

---

## Requisitos

- Python 3.12
- Cuenta de Pinecone (el plan gratuito alcanza)
- No requiere API key de OpenAI: los embeddings se generan localmente

---

## Replicar el índice desde cero

### 1. Entorno e instalación

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1        # Windows PowerShell
# source venv/bin/activate         # Linux / macOS

pip install -r requirements.txt
```

### 2. Variables de entorno

Crear un archivo `.env` en la raíz:

```
PINECONE_API_KEY=tu_api_key_de_pinecone
INDEX_NAME=rag-preentrega4
```

### 3. Crear el índice

```bash
python src/setup_index.py
```

El script verifica si el índice existe y lo crea solo si hace falta (es
idempotente: se puede correr las veces que sea). Configuración:

| Parámetro | Valor |
|---|---|
| Dimensión | 384 |
| Métrica | cosine |
| Tipo | Serverless |
| Cloud / Región | AWS / us-east-1 |
| Namespace | `PREENTREGA_CLASE_4` |

Salida esperada la primera vez:

```
Index: rag-preentrega4 - Dimension: 384
Total vector count: 0
Namespaces: {}
```

### 4. Ingesta

```bash
python src/ingest.py
```

La primera ejecución descarga el modelo de embeddings (~470 MB) y tarda unos
minutos vectorizando en CPU. Al terminar:

- los vectores quedan en Pinecone, en el namespace `PREENTREGA_CLASE_4`
- se genera `chunks.json` en la raíz

Para verificar que entró todo, volver a correr `python src/setup_index.py`:
`Total vector count` debe ser mayor a 0 y el namespace debe aparecer en la lista.

> **Re-ingestar:** cada chunk recibe un ID nuevo en cada corrida, así que volver a
> ejecutar `ingest.py` duplica los vectores en vez de sobreescribirlos. Antes de
> re-ingestar hay que vaciar el namespace con
> `pc.Index(INDEX_NAME).delete(delete_all=True, namespace=NAMESPACE)`.

### 5. Probar el recuperador

```bash
python src/rag_system.py
```

### 6. Evaluar

```bash
python src/evaluate.py
```

---

## Pipeline de ingesta

1. **Lectura.** Un lector por formato:
   - `.md` — lectura directa, un documento por archivo
   - `.pdf` — `PyPDFLoader`, un documento por página
   - `.json` — parseo manual, un documento por sección (el subtítulo se concatena
     al contenido para no perder esa señal en la búsqueda)

2. **Metadata.** Los tres lectores producen el mismo esquema, para que los filtros
   funcionen de forma uniforme sobre todo el corpus:

   ```json
   {"source": "var_videoarbitraje.pdf", "categoria": "reglamento", "page": 1}
   ```

   La metadata que `PyPDFLoader` genera por defecto (13 claves: `producer`,
   `creator`, `moddate`, `trapped`...) se descarta y se reemplaza por estas tres.
   Pinecone limita la metadata a 40 KB por vector y el texto del chunk se guarda
   ahí adentro, así que cada clave de más resta espacio útil.

3. **Limpieza.** Colapso de espacios y saltos de línea repetidos, sobre todo por
   los PDFs.

4. **Chunking.** `RecursiveCharacterTextSplitter` midiendo en **tokens**, con el
   tokenizer del propio modelo de embeddings
   (`RecursiveCharacterTextSplitter.from_huggingface_tokenizer`).
   `chunk_size=500`, `chunk_overlap=50`.

5. **Carga.** `PineconeVectorStore.from_documents()` con `namespace` explícito. El
   texto del chunk se guarda dentro de la metadata bajo la clave `text`
   (comportamiento por defecto de LangChain vía `text_key`), de modo que recuperar
   un chunk no requiere una consulta adicional a otra base de datos.

6. **Persistencia local.** Los chunks se guardan en `chunks.json`, necesario para
   BM25 (ver más abajo).

---

## Recuperador híbrido

La clase `RAGSystem` encapsula un `EnsembleRetriever` que combina:

**Vectorial (Pinecone)** — busca por significado. Encuentra la respuesta a
"¿quién ganó más Libertadores?" aunque el texto diga "máximo ganador histórico".

**Léxico (BM25)** — busca coincidencias literales. Es el que rescata "Regla 11",
"IFAB", "catenaccio" o "Helenio Herrera", donde los embeddings son débiles.

### Por qué BM25 necesita `chunks.json`

BM25 no consulta Pinecone: construye un índice invertido en memoria y necesita la
lista completa de chunks en local. Sin `chunks.json`, cada arranque tendría que
releer los 5 archivos y re-chunkear todo.

### Preprocesado de BM25

El `preprocess_func` por defecto de `BM25Retriever` es un `text.split()` pelado,
que deja la puntuación pegada a las palabras y distingue mayúsculas — con él,
`"IFAB,"` y `"ifab"` son términos distintos y una consulta no matchea la otra. Se
reemplaza por una función que pasa a minúsculas y sustituye por espacio todo
carácter que no sea alfanumérico.

### Fusión de resultados

`EnsembleRetriever` usa *Reciprocal Rank Fusion*. Es la respuesta a un problema
concreto: los puntajes de BM25 y la similitud coseno de Pinecone están en escalas
distintas y no son comparables. RRF ignora los puntajes y usa solo la **posición**:

```
puntaje += peso / (posición + 60)
```

Un documento que aparece en ambas listas suma los dos aportes, y por eso los
chunks que ganan por significado *y* por palabras exactas terminan arriba. Ahí
está el valor real del híbrido.

Pesos usados: **0.3 léxico / 0.7 vectorial**.

> `EnsembleRetriever` devuelve la unión deduplicada de ambas listas, es decir hasta
> `k1 + k2` documentos (10 en este caso), no `k`. `RAGSystem.search_query()`
> recorta el resultado a los primeros `TOP_K`.

---

## Evaluación

`golden_set.json` contiene 5 pares pregunta / documento esperado, uno por cada
documento del corpus, cubriendo los tres formatos.

Para cada pregunta se recuperan los top-5 chunks y se extrae la lista de sus
`source`:

- **Recall@5** — 1 si el documento esperado está entre los 5 sources, 0 si no.
  Promediado sobre las 5 preguntas.
- **Precision@5** — cuántos de los 5 sources coinciden con el esperado, dividido
  por la cantidad de resultados. Promediado sobre las 5 preguntas.

---

## Decisiones técnicas

### Dimensión 384 en lugar de 1536

La consigna sugiere 1536 asumiendo `text-embedding-3-small` de OpenAI. Este
proyecto usa **`intfloat/multilingual-e5-small`**, un modelo local: no requiere API
key, no tiene costo por token y está entrenado en 100 idiomas, lo cual importa
porque el corpus está en español. Su salida es de 384 dimensiones, así que el
índice se crea con ese valor.

La dimensión del índice es inmutable en Pinecone: si no coincide con la del modelo,
cada `upsert` falla con un error de dimension mismatch.

### Prefijos `query:` y `passage:`

Los modelos de la familia E5 fueron entrenados con prefijos obligatorios:
`"passage: "` para los documentos y `"query: "` para las consultas. Omitirlos
degrada la precisión sin producir ningún error visible.

`HuggingFaceEmbeddings` expone dos diccionarios separados para esto —
`encode_kwargs` (documentos) y `query_encode_kwargs` (consultas)— así que el
prefijo se aplica automáticamente de cada lado. Se resuelve ahí y no concatenándolo
al texto, para que el prefijo no quede almacenado en la metadata de Pinecone y no
aparezca en los chunks recuperados.

### Chunk size de 500 tokens

La consigna recomienda 500-800 tokens. Se usa el extremo bajo del rango por el
límite del modelo: `multilingual-e5-small` tiene `max_seq_length = 512`, y todo lo
que exceda ese límite se trunca silenciosamente al vectorizar.

El conteo se hace con el tokenizer del propio modelo (XLM-RoBERTa) y no con
`tiktoken`. Cada modelo tiene su vocabulario, y el mismo texto en español produce
distinta cantidad de tokens según cuál se use: medir con el tokenizer equivocado
haría que el `chunk_size` y el límite del modelo no hablen el mismo idioma.

### Namespace

Toda la ingesta va al namespace `PREENTREGA_CLASE_4` y las consultas se restringen
a él. En un índice compartido, no aislar por namespace hace que la búsqueda sea más
ruidosa y más lenta.

---

## Limitaciones

- **El golden set es chico** (5 preguntas, una por documento). Los valores son
  indicativos, no estadísticamente significativos.
- **El corpus es chico** (5 documentos). Un Recall@5 de 1.00 es más fácil de
  alcanzar acá que sobre miles de documentos.
- **Precision@5 está acotada hacia arriba**: `k=5` fuerza a devolver 5 resultados
  aunque el documento correcto tenga menos de 5 chunks.
- **La relevancia se mide a nivel documento, no a nivel chunk.** Un chunk del
  documento correcto pero que no contiene la respuesta cuenta igual como acierto.
- **Los pesos del ensemble (0.3 / 0.7) no fueron optimizados** de forma sistemática.
  `evaluate.py` sirve justamente para probar otras combinaciones y comparar.

## Autor
Santiago Iannello
