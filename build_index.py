# build_index.py
# Bikin knowledge base RAG pakai ChromaDB (sama seperti rag/ingest.ipynb, tapi bisa jalan lokal).
#
# Sumber : rag/cattle_all_articles.json
# Hasil  : rag/cattle_chroma_db/  (collection "cattle_research", cosine)
#
# Cara jalan:
#   python build_index.py            -> tambah/update data ke database yang ada
#   python build_index.py --reset    -> hapus database lama, bangun ulang dari nol
# (butuh internet untuk download model embedding saat pertama kali)

import json
import shutil
import sys
from pathlib import Path

import chromadb

BASE_DIR = Path(__file__).resolve().parent
ARTICLES_FILE = BASE_DIR / "rag" / "cattle_all_articles.json"
DB_DIR = BASE_DIR / "rag" / "cattle_chroma_db"
COLLECTION_NAME = "cattle_research"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_SIZE = 1000
OVERLAP = 200       # harus sama dengan CHUNK_OVERLAP di agent.py
BATCH_SIZE = 100


def split_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def make_chunks():
    f = open(ARTICLES_FILE, "r", encoding="utf-8")
    all_articles = json.load(f)
    f.close()

    documents = []
    metadatas = []
    ids = []

    for index in range(len(all_articles)):
        article = all_articles[index]
        text = article.get("text", "")
        if not text.strip():
            continue

        source = article.get("source", "Unknown")
        chunks = split_text(text)

        for chunk_index in range(len(chunks)):
            if source == "CGIAR Research Corpus":
                chunk_id = "cgiar_" + str(article["document_id"]) + "_" + str(chunk_index)
            else:
                chunk_id = "wiki_" + str(article.get("language", "unknown")) + "_" + str(index) + "_" + str(chunk_index)

            documents.append(chunks[chunk_index])
            ids.append(chunk_id)
            metadatas.append({
                "title": str(article.get("title", "")),
                "authors": "",
                "year": str(article.get("year", "")),
                "category": str(article.get("category", "general")),
                "doi": "",
                "filename": "",
                "source": str(source),
                "language": str(article.get("language", "unknown")),
                "url": str(article.get("url", "")),
                "license": str(article.get("license", "")),
                "chunk_index": chunk_index,
            })

    return documents, metadatas, ids


def main():
    if not ARTICLES_FILE.exists():
        sys.exit("File tidak ditemukan: " + str(ARTICLES_FILE))

    if "--reset" in sys.argv and DB_DIR.exists():
        shutil.rmtree(DB_DIR)
        print("Database lama dihapus:", DB_DIR)

    documents, metadatas, ids = make_chunks()
    print("Jumlah chunk:", len(documents))

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL)

    DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    for i in range(0, len(documents), BATCH_SIZE):
        batch_documents = documents[i:i + BATCH_SIZE]
        embeddings = model.encode(
            batch_documents, show_progress_bar=False, convert_to_numpy=True
        ).tolist()

        collection.upsert(
            ids=ids[i:i + BATCH_SIZE],
            documents=batch_documents,
            metadatas=metadatas[i:i + BATCH_SIZE],
            embeddings=embeddings,
        )

        if (i // BATCH_SIZE) % 20 == 0:
            print("Batch", i // BATCH_SIZE + 1, "dari", (len(documents) + BATCH_SIZE - 1) // BATCH_SIZE, flush=True)

    print("Selesai. Total data di ChromaDB:", collection.count())
    print("Tersimpan di", DB_DIR)


if __name__ == "__main__":
    main()
