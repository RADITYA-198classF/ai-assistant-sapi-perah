import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver

# ----- path file -----
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "saved_models" / "hybrid_milk_yield_model.pkl"
CHROMA_DIR = BASE_DIR / "rag" / "cattle_chroma_db"
COLLECTION_NAME = "cattle_research"

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_LLM = "gemini-3.6-flash"

# ----- pengaturan pencarian -----
CANDIDATES = 30          # jumlah kandidat dari ChromaDB
TOP_K_PER_LANGUAGE = 6   # jumlah hasil akhir tiap bahasa
MAX_CHUNKS_PER_ARTICLE = 2
NEIGHBORS = 1            # chunk sebelum dan sesudah ikut digabung biar tidak terpotong
CHUNK_OVERLAP = 200      # sama dengan overlap saat ingest (dibuang waktu chunk tetangga digabung)

# ----- variabel global (supaya model tidak dimuat berulang-ulang) -----
artifacts = None
embedder = None
rag_store = None
llm_query = None
agents_cache = {}
agent_memory = InMemorySaver()


# 1. MODEL MACHINE LEARNING

def get_artifacts():
    # muat model sekali saja
    global artifacts
    if artifacts is None:
        artifacts = joblib.load(MODEL_PATH)
    return artifacts


def get_category_options():
    # ambil pilihan kategori dari OneHotEncoder
    preprocessor = get_artifacts()["preprocessor"]
    options = {}
    for nama, transformer, columns in preprocessor.transformers_:
        if hasattr(transformer, "categories_"):
            for i in range(len(columns)):
                kolom = columns[i]
                options[kolom] = []
                for c in transformer.categories_[i]:
                    options[kolom].append(str(c))
    return options


def predict_cattle(input_data):
    art = get_artifacts()
    features_list = art["feature_columns"]
    preprocessor = art["preprocessor"]
    classification_model = art["classification_model"]
    regression_model = art["regression_model"]
    encoding = art["classification_encoding"]

    input_df = pd.DataFrame([input_data])[features_list]
    X = preprocessor.transform(input_df)

    # 1) klasifikasi sakit / tidak
    prediction = str(classification_model.predict(X)[0])
    if prediction == "Healthy":
        prediction = "Not Sick"
    disease_code = encoding[prediction]

    class_result = {"disease_prediction": prediction, "disease_code": disease_code}

    if hasattr(classification_model, "predict_proba"):
        probs = classification_model.predict_proba(X)[0]
        class_result["probabilities"] = {}
        for label, p in zip(classification_model.classes_, probs):
            class_result["probabilities"][str(label)] = round(float(p), 4)

    # 2) regresi produksi susu (hasil klasifikasi ikut jadi fitur)
    X_reg = np.hstack([X, np.array([[disease_code]])])
    milk = regression_model.predict(X_reg)[0]
    regg_result = {"predicted_milk_yield": round(float(milk), 2)}

    return class_result, regg_result


# 2. RAG (ChromaDB)

def get_embedder():
    global embedder
    if embedder is None:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer(EMBEDDING_MODEL)
    return embedder


rag_lock = threading.Lock()


def get_rag_store():
    # dikunci supaya ChromaDB tidak dibuka bersamaan oleh beberapa pengunjung
    with rag_lock:
        store, pesan = _buka_rag_store()
        if store is None and pesan.startswith("Gagal"):
            try:
                # buang koneksi yang setengah jadi, lalu coba sekali lagi
                from chromadb.api.client import SharedSystemClient
                SharedSystemClient.clear_system_cache()
                store, pesan = _buka_rag_store()
            except Exception:
                pass
        return store, pesan


def _buka_rag_store():
    # return (collection, pesan). collection = None kalau database belum ada / rusak
    global rag_store

    if rag_store is not None:
        return rag_store, "OK (" + str(rag_store.count()) + " chunk)"

    if not CHROMA_DIR.exists():
        return None, "Database ChromaDB belum dibuat. Jalankan: python build_index.py"

    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(COLLECTION_NAME)
        jumlah = collection.count()
        if jumlah == 0:
            return None, "Collection ChromaDB masih kosong. Jalankan: python build_index.py --reset"

        rag_store = collection
        return rag_store, "OK (" + str(jumlah) + " chunk)"
    except Exception as e:
        return None, "Gagal membuka ChromaDB (coba: python build_index.py --reset): " + str(e)[:150]


def retrieve_bilingual(queries):
    collection, pesan = get_rag_store()
    if collection is None:
        return []

    model = get_embedder()
    hasil = []

    for lang in ["id", "en"]:
        vec = model.encode(queries[lang]).tolist()
        res = collection.query(
            query_embeddings=[vec],
            n_results=CANDIDATES,
            where={"language": lang},
            include=["documents", "metadatas", "distances"],
        )

        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        sudah_dipakai = set()
        per_artikel = {}
        jumlah = 0

        for i in range(len(ids)):
            if jumlah >= TOP_K_PER_LANGUAGE:
                break

            chunk_id = ids[i]
            if chunk_id in sudah_dipakai:
                continue

            # id chunk berbentuk <id artikel>_<nomor chunk>
            art_id = chunk_id.rsplit("_", 1)[0]
            if per_artikel.get(art_id, 0) >= MAX_CHUNKS_PER_ARTICLE:
                continue

            hit = metas[i]
            nomor = int(hit.get("chunk_index", 0))

            # gabungkan chunk tetangga yang artikelnya sama
            teks_chunk = {nomor: docs[i]}
            sudah_dipakai.add(chunk_id)

            tetangga_id = []
            for n in range(nomor - NEIGHBORS, nomor + NEIGHBORS + 1):
                if n < 0 or n == nomor:
                    continue
                nid = art_id + "_" + str(n)
                if nid not in sudah_dipakai:
                    tetangga_id.append(nid)

            if tetangga_id:
                tetangga = collection.get(ids=tetangga_id, include=["documents"])
                for k in range(len(tetangga["ids"])):
                    n = int(tetangga["ids"][k].rsplit("_", 1)[1])
                    teks_chunk[n] = tetangga["documents"][k]
                    sudah_dipakai.add(tetangga["ids"][k])

            per_artikel[art_id] = per_artikel.get(art_id, 0) + 1
            jumlah += 1

            # urutkan, lalu buang bagian overlap pada chunk yang menyambung
            isi = ""
            urutan = sorted(teks_chunk.keys())
            for k in range(len(urutan)):
                n = urutan[k]
                teks = teks_chunk[n]
                if k > 0 and urutan[k - 1] == n - 1:
                    teks = teks[CHUNK_OVERLAP:]
                isi = isi + teks + " "

            hasil.append({
                "title": hit.get("title", ""),
                "language": lang,
                "source": hit.get("source", ""),
                "url": hit.get("url", ""),
                "content": isi.strip(),
                "score": 1 - float(dists[i]),  # jarak cosine -> kemiripan
            })

    return hasil


# 3. AGENT

AGENT_1_PROMPT = """
Kamu adalah AI Agent 1, Predictive Execution
and Interpretation Agent.

Kamu menerima hasil prediksi aktual dari sistem.

Tugas:
1. Interpretasikan hasil klasifikasi kesehatan sapi.
2. Interpretasikan estimasi produksi susu.
3. Jelaskan probabilitas klasifikasi jika tersedia.
4. Hubungkan kondisi kesehatan dengan produktivitas susu.
5. Jangan melakukan prediksi ulang.
6. Jangan mengarang atau mengubah angka hasil prediksi.

Hasil model berasal dari dataset sintetis.
Hasil bukan diagnosis veteriner tervalidasi.

Berikan interpretasi secara sistematis dalam bahasa Indonesia. Tugasmu bukan untuk memberikan rekomendasi melainkan interpretasi
prediksi keshatan sapi dan produktivitas susu.
"""

AGENT_2_PROMPT = """
Kamu adalah AI Agent 2, yaitu RAG-Based Explanation
and Recommendation Agent untuk sistem kesehatan
dan produktivitas sapi perah.

Kamu menerima hasil prediksi dan interpretasi dari Agent 1.

TUGAS:
1. Pahami kondisi kesehatan dan produksi susu berdasarkan
    hasil Agent 1.
2. Identifikasi topik yang membutuhkan referensi.
3. Gunakan bilingual_query_tool untuk menghasilkan query
    bahasa Indonesia dan Inggris.
4. Gunakan hasil query tersebut sebagai input rag_tool.
5. Analisis referensi yang ditemukan.
6. Buat penjelasan dan rekomendasi yang relevan.

ATURAN:
- Jangan mengubah hasil prediksi Agent 1.
- Jangan mengarang informasi atau referensi.
- Gunakan referensi yang benar-benar ditemukan oleh RAG.
- Bedakan sumber ensiklopedis dan penelitian ilmiah.
- Jika referensi tidak ditemukan, sampaikan keterbatasannya.
- Jangan menyebut hasil prediksi sebagai diagnosis klinis
  yang sudah tervalidasi.

FORMAT OUTPUT:
1. Ringkasan kondisi sapi.
2. Query pencarian bahasa Indonesia.
3. Query pencarian bahasa Inggris.
4. Penjelasan berdasarkan referensi.
5. Rekomendasi kesehatan dan manajemen pakan.
6. Referensi yang digunakan.
7. Keterbatasan informasi.

Contoh format output:
<jawaban> (<judul sumber>:<link sumber>)
"""


def ambil_teks(content):
    # isi pesan dari LLM bisa berupa string atau list, jadi diubah ke string dulu
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        teks = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                teks.append(item.get("text", ""))
            elif isinstance(item, str):
                teks.append(item)
        return "\n".join(teks)

    return str(content)


def extract_agent_text(response):
    return ambil_teks(response["messages"][-1].content)


@tool
def predictive_tool(input_data: dict) -> dict:
    """
    Melakukan prediksi kesehatan sapi dan estimasi produksi susu.

    Input berupa dictionary yang berisi seluruh 30 fitur
    yang dibutuhkan model.

    Output berisi hasil klasifikasi kesehatan sapi dan
    prediksi produksi susu.
    """
    class_result, regg_result = predict_cattle(input_data)
    return {"classification_result": class_result, "regression_result": regg_result}


@tool
def rag_tool(queries: dict) -> str:
    """
    Mengambil referensi dari knowledge base (ChromaDB) berdasarkan dua query:
    bahasa Indonesia dan bahasa Inggris.

    Input:
    {
        "id": "query bahasa Indonesia",
        "en": "query bahasa Inggris"
    }
    """
    hasil = {"indonesian_references": [], "english_references": []}

    store, status = get_rag_store()
    if store is None:
        hasil["note"] = "Knowledge base (ChromaDB) belum tersedia sehingga tidak ada referensi yang bisa diambil. Detail: " + status
        return json.dumps(hasil, ensure_ascii=False)

    for item in retrieve_bilingual(queries):
        ref = {
            "title": item["title"],
            "source": item["source"],
            "url": item["url"],
            "content": item["content"],
        }
        if item["language"] == "id":
            hasil["indonesian_references"].append(ref)
        else:
            hasil["english_references"].append(ref)

    return json.dumps(hasil, ensure_ascii=False, indent=2)


@tool
def bilingual_query_tool(query: str) -> dict:
    """
    Menghasilkan query pencarian referensi dalam bahasa
    Indonesia dan Inggris berdasarkan pertanyaan pengguna.
    """
    prompt = f"""
    Buat dua query pencarian referensi berdasarkan pertanyaan berikut.

    Pertanyaan:
    {query}

    Format:
    ID: [query bahasa Indonesia]
    EN: [query bahasa Inggris]

    Buat query singkat dan fokus.
    Jangan berikan penjelasan tambahan.
    """
    jawaban = llm_query.invoke(prompt)
    teks = ambil_teks(jawaban.content)

    # kalau gagal dibaca, pakai pertanyaan aslinya
    id_query = query
    en_query = query
    for line in teks.splitlines():
        line = line.strip()
        if line.startswith("ID:"):
            id_query = line.split(":", 1)[1].strip()
        elif line.startswith("EN:"):
            en_query = line.split(":", 1)[1].strip()

    return {"id": id_query, "en": en_query}


def build_agents(api_key, model_name):
    global llm_query

    # kalau sudah pernah dibuat, pakai lagi
    key = (api_key, model_name)
    if key in agents_cache:
        llm_query = agents_cache[key][2]
        return agents_cache[key][0], agents_cache[key][1]

    llm1 = ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=api_key)
    llm2 = ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=api_key)
    llm_query = llm2

    agent_1 = create_agent(model=llm1, tools=[], system_prompt=AGENT_1_PROMPT)
    agent_2 = create_agent(
        model=llm2,
        tools=[bilingual_query_tool, rag_tool],
        system_prompt=AGENT_2_PROMPT,
        checkpointer=agent_memory,
    )

    agents_cache[key] = (agent_1, agent_2, llm2)
    return agent_1, agent_2


# 4. ALUR UTAMA
# Input -> Predictive Tool -> Agent 1 -> Query Tool -> RAG -> Agent 2

def run_cattle_ai_system(user_question, input_data, session_id, api_key, model_name=DEFAULT_LLM):
    agent_1, agent_2 = build_agents(api_key, model_name)

    # prediksi dijalankan langsung oleh Python
    predictive_result = predictive_tool.invoke({"input_data": input_data})

    # --- Agent 1 ---
    agent_1_input = f"""
    Data hasil asli dari pengguna:

    {json.dumps(input_data, ensure_ascii=False, indent=2)}

    Hasil aktual Predictive Tool:

    {json.dumps(predictive_result, ensure_ascii=False, indent=2)}

    Pertanyaan pengguna:
    {user_question}

    Interpretasikan hasil tersebut.
    Jangan melakukan prediksi ulang.
    """
    resp1 = agent_1.invoke({"messages": [{"role": "user", "content": agent_1_input}]})
    agent_1_result = extract_agent_text(resp1)

    # --- Agent 2 ---
    agent_2_input = f"""
    Hasil interpretasi Agent 1:

    {agent_1_result}

    Pertanyaan awal:
    {user_question}

    Gunakan bilingual_query_tool terlebih dahulu.
    Kemudian gunakan rag_tool berdasarkan hasil query tersebut.
    Buat penjelasan dan rekomendasi berdasarkan referensi.
    Jangan mengarang referensi.
    """
    resp2 = agent_2.invoke(
        {"messages": [{"role": "user", "content": agent_2_input}]},
        config={"configurable": {"thread_id": session_id}},
    )
    agent_2_result = extract_agent_text(resp2)

    # Ambil pesan tool dari giliran ini saja
    # (riwayat thread juga berisi giliran sebelumnya)
    messages = resp2["messages"]
    last_human = 0
    for i in range(len(messages)):
        if getattr(messages[i], "type", "") == "human":
            last_human = i

    query_results = []
    rag_results = []
    for m in messages[last_human + 1:]:
        if getattr(m, "type", "") == "tool":
            if getattr(m, "name", "") == "bilingual_query_tool":
                query_results.append(m.content)
            elif getattr(m, "name", "") == "rag_tool":
                rag_results.append(m.content)

    return {
        "predictive_result": predictive_result,
        "agent_1_result": agent_1_result,
        "bilingual_queries": query_results,
        "rag_results": rag_results,
        "agent_2_result": agent_2_result,
    }
