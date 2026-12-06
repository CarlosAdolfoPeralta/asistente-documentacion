
from pathlib import Path
import fitz
import json
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# 1. Buscar los documentos PDF
CARPETA_DOCUMENTOS = Path("documents")

documentos = list(CARPETA_DOCUMENTOS.glob("*.pdf"))

if not documentos:
    raise FileNotFoundError("No se encontraron archivos PDF en documents/")

# 2. Extraer el texto de cada página
paginas = []

for documento in documentos:
    pdf = fitz.open(documento)

    for numero, pagina in enumerate(pdf, start=1):
        texto = pagina.get_text().strip()

        if texto:
            paginas.append({
                "texto": texto,
                "archivo": documento.name,
                "pagina": numero
            })

    pdf.close()

print(f"Documentos encontrados: {len(documentos)}")
print(f"Páginas con texto extraído: {len(paginas)}")

# 3. Dividir cada página en chunks
CHUNK_SIZE = 1000
OVERLAP = 200

chunks = []

for pagina in paginas:
    texto = pagina["texto"]

    inicio = 0

    while inicio < len(texto):
        fin = inicio + CHUNK_SIZE

        chunks.append({
            "texto": texto[inicio:fin],
            "archivo": pagina["archivo"],
            "pagina": pagina["pagina"]
        })

        inicio += CHUNK_SIZE - OVERLAP

print(f"Chunks generados: {len(chunks)}")



# 4. Generar embeddings

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

textos = [chunk["texto"] for chunk in chunks]

embeddings = model.encode(textos)
embeddings = np.array(embeddings, dtype="float32")

print("Dimensiones de los embeddings:", embeddings.shape)

# 5. Crear el índice FAISS


faiss.normalize_L2(embeddings)

indice = faiss.IndexFlatIP(embeddings.shape[1])
indice.add(embeddings)

print("Vectores almacenados:", indice.ntotal)

# 6. Guardar el índice y los chunks
carpeta_salida = Path("vector_store")
carpeta_salida.mkdir(exist_ok=True)

faiss.write_index(
    indice,
    str(carpeta_salida / "indice.faiss")
)

with open(carpeta_salida / "chunks.json", "w", encoding="utf-8") as archivo:
    json.dump(chunks, archivo, ensure_ascii=False, indent=4)

print("Índice y chunks guardados correctamente.")
