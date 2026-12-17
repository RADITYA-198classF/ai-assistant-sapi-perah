import base64
import json
import os
import uuid

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import agent

# baca file .env (kalau ada)
load_dotenv(agent.BASE_DIR / ".env")

LOGO = str(agent.BASE_DIR / "assets" / "logo_sapi.svg")

st.set_page_config(page_title="AI Assistant Sapi Perah", page_icon=LOGO, layout="wide")


# TAMPILAN: tema peternakan (hanya warna & gaya, tidak mengubah fitur)
# foto tiap halaman: (file lokal di folder assets, nama file di Wikimedia Commons)
FOTO_HALAMAN = {
    "Dashboard": ("dashboard.jpg", "Holstein_dairy_cows.jpg"),
    "Prediksi Kesehatan & Susu": ("prediksi.jpg", "Holstein_cows_on_fields.jpg"),
    "AI Assistant": ("chat.jpg", "Cow_female_black_white.jpg"),
}


def foto_css(judul):
    lokal, commons = FOTO_HALAMAN[judul]
    path = agent.BASE_DIR / "assets" / lokal
    if path.exists():
        return "url('data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode() + "')"
    return f"url('https://commons.wikimedia.org/wiki/Special:FilePath/{commons}?width=1280')"


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600&family=Nunito:wght@400;600;700&display=swap');
.stApp { font-family: 'Nunito', sans-serif;
  background: linear-gradient(180deg, #E3F1FA 0%, #F8FBFD 320px, #FBFCFA 100%); }
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { font-family: 'Fredoka', sans-serif !important; color: #254C33 !important; }
h1 { min-height: 280px; display: flex; align-items: flex-end; padding: 28px !important;
  border-radius: 24px; color: #FFFFFF !important; text-shadow: 0 2px 8px rgba(0,0,0,.6);
  background: linear-gradient(180deg, transparent 40%, rgba(20,50,30,.75)),
    var(--foto) center 55% / cover no-repeat, #5E8C55; }
[data-testid="stSidebar"] { border-right: 1px solid #D5E6F0;
  background: linear-gradient(180deg, #FFFFFF calc(100% - 230px), rgba(255,255,255,0) 100%),
    var(--foto) bottom / auto 230px no-repeat, #FFFFFF; }
[data-testid="stSidebarHeader"] { height: auto; padding-top: 16px; }
img[data-testid="stSidebarLogo"], [data-testid="stSidebarHeader"] img { height: 96px !important; width: 96px !important; max-width: none; }
[data-testid="stMetric"], [data-testid="stExpander"] details, [data-testid="stChatMessage"] {
  background: #FFFFFF; border: 1px solid #DCE8EF; border-radius: 16px; }
[data-testid="stMetric"] { padding: 14px 18px; border-left: 6px solid #E3A92F; }
[data-testid="stChatMessage"] { padding: 14px; }
.stButton button { background: #FFFFFF; border: 1.5px solid #A9CF8E; border-radius: 999px; }
.stButton button:hover { background: #EEF7E8; border-color: #3E7C4F; }
[data-testid="stSidebarNavLink"] { border-radius: 14px; padding: 10px 14px; margin-bottom: 4px;
  transition: transform .15s ease, background .2s ease; }
[data-testid="stSidebarNavLink"] span { font-family: 'Fredoka', sans-serif !important;
  font-size: 1.12rem; font-weight: 500; color: #254C33 !important; }
[data-testid="stSidebarNavLink"]:hover { background: #EEF7E8; transform: translateX(4px); }
[data-testid="stSidebarNavLink"]:active { transform: scale(.93); background: #D5EBC9; }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: #3E7C4F;
  box-shadow: 0 4px 10px rgba(62,124,79,.3); animation: klik .35s ease; }
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: #FFFFFF !important; }
@keyframes klik { 0% { transform: scale(1); } 40% { transform: scale(.92); }
  75% { transform: scale(1.04); } 100% { transform: scale(1); } }
@media (prefers-reduced-motion: reduce) { [data-testid="stSidebarNavLink"] { animation: none !important; transition: none; } }
</style>
""".strip()

st.markdown(CSS, unsafe_allow_html=True)
st.logo(LOGO, size="large")


# DAFTAR INPUT
# format numerik: nama fitur: (label, min, max, default, step)
NUMERIC = {
    "Age_Months": ("Usia (bulan)", 24, 143, 48, 1),
    "Weight_kg": ("Berat badan (kg)", 250, 750, 450, 5),
    "Parity": ("Paritas (jumlah kelahiran)", 1, 6, 2, 1),
    "Days_in_Milk": ("Hari laktasi (Days in Milk)", 1, 364, 120, 1),
    "Previous_Week_Avg_Yield": ("Rata-rata produksi susu minggu lalu (L)", 0.0, 40.0, 20.0, 0.5),
    "Milking_Interval_hrs": ("Interval pemerahan (jam)", 6, 24, 12, 1),
    "Feed_Quantity_kg": ("Jumlah pakan (kg)", 3.0, 25.0, 15.0, 0.5),
    "Water_Intake_L": ("Konsumsi air (L)", 20, 120, 60, 1),
    "Walking_Distance_km": ("Jarak berjalan (km)", 0.5, 12.0, 3.0, 0.5),
    "Rumination_Time_hrs": ("Waktu memamah biak (jam)", 4.0, 14.0, 8.0, 0.5),
    "Resting_Hours": ("Waktu istirahat (jam)", 5.0, 18.0, 8.0, 0.5),
    "Ambient_Temperature_C": ("Suhu lingkungan (°C)", -10, 45, 28, 1),
    "Humidity_percent": ("Kelembapan (%)", 10, 100, 65, 1),
    "Body_Temperature_C": ("Suhu tubuh (°C)", 36.0, 42.0, 38.5, 0.1),
    "Heart_Rate_bpm": ("Detak jantung (bpm)", 30, 120, 70, 1),
    "Respiratory_Rate": ("Laju pernapasan (napas/menit)", 10, 55, 25, 1),
}

# format: nama fitur: (label, default)
# pilihannya diambil dari encoder model
CATEGORICAL = {
    "Breed": ("Ras sapi", "Holstein-Friesian"),
    "Management_System": ("Sistem pemeliharaan", "Intensive"),
    "Feed_Type": ("Jenis pakan", "Mixed_Feed"),
    "Region": ("Wilayah", "Europe_NA"),
    "Climate_Zone": ("Zona iklim", "Temperate"),
    "Season": ("Musim", "Summer"),
}

BINARY = {
    "FMD_Vaccine": "Vaksin FMD (PMK)",
    "Brucellosis_Vaccine": "Vaksin Brucellosis",
    "HS_Vaccine": "Vaksin HS (Ngorok)",
    "BQ_Vaccine": "Vaksin BQ (Radang Paha)",
    "Anthrax_Vaccine": "Vaksin Anthrax",
    "IBR_Vaccine": "Vaksin IBR",
    "BVD_Vaccine": "Vaksin BVD",
    "Rabies_Vaccine": "Vaksin Rabies",
}

# tab di form: nama tab: (daftar fitur, jumlah kolom)
FORM_TABS = {
    "Profil Sapi": (["Breed", "Management_System", "Age_Months", "Weight_kg", "Parity",
                     "Days_in_Milk", "Previous_Week_Avg_Yield", "Milking_Interval_hrs"], 2),
    "Pakan & Aktivitas": (["Feed_Type", "Feed_Quantity_kg", "Water_Intake_L", "Walking_Distance_km",
                           "Rumination_Time_hrs", "Resting_Hours"], 2),
    "Lingkungan": (["Region", "Climate_Zone", "Season", "Ambient_Temperature_C", "Humidity_percent"], 2),
    "Kondisi Fisiologis": (["Body_Temperature_C", "Heart_Rate_bpm", "Respiratory_Rate"], 3),
    "Vaksinasi": (list(BINARY), 4),
}

SUGGESTIONS = [
    "Jelaskan hasil prediksi kesehatan dan produksi susu sapi ini.",
    "Apa rekomendasi pakan untuk meningkatkan produksi susu?",
    "Apa yang perlu saya perbaiki dari manajemen sapi ini?",
]

OPTIONS = agent.get_category_options()


# FUNGSI INPUT

def init_inputs():
    # isi nilai awal kalau belum ada
    for f in NUMERIC:
        if "in_" + f not in st.session_state:
            st.session_state["in_" + f] = NUMERIC[f][3]
    for f in CATEGORICAL:
        if "in_" + f not in st.session_state:
            st.session_state["in_" + f] = CATEGORICAL[f][1]
    for f in BINARY:
        if "in_" + f not in st.session_state:
            st.session_state["in_" + f] = True

    # baris ini supaya nilai input tidak hilang waktu pindah halaman
    for f in list(NUMERIC) + list(CATEGORICAL) + list(BINARY):
        st.session_state["in_" + f] = st.session_state["in_" + f]


def render_input(feature):
    key = "in_" + feature
    if feature in NUMERIC:
        label, low, high, default, step = NUMERIC[feature]
        st.slider(label, low, high, step=step, key=key)
    elif feature in CATEGORICAL:
        label = CATEGORICAL[feature][0]
        st.selectbox(label, OPTIONS[feature], key=key,
                     format_func=lambda x: x.replace("_", " "))
    else:
        st.toggle(BINARY[feature], key=key)


def cow_form():
    # form data sapi (dipakai di halaman Prediksi dan Chat)
    tabs = st.tabs(list(FORM_TABS))
    i = 0
    for nama_tab in FORM_TABS:
        features, n_cols = FORM_TABS[nama_tab]
        with tabs[i]:
            cols = st.columns(n_cols)
            j = 0
            for feature in features:
                with cols[j % n_cols]:
                    render_input(feature)
                j += 1
        i += 1


def get_input_data():
    data = {}
    for f in list(NUMERIC) + list(CATEGORICAL):
        data[f] = st.session_state["in_" + f]
    for f in BINARY:
        data[f] = int(st.session_state["in_" + f])
    return data


@st.cache_data(show_spinner=False)
def run_prediction(data_json):
    class_result, regg_result = agent.predict_cattle(json.loads(data_json))
    return class_result, regg_result


def get_prediction():
    data = get_input_data()
    class_result, regg_result = run_prediction(json.dumps(data, sort_keys=True))
    return data, class_result, regg_result


def show_result_cards(data, class_result, regg_result):
    sakit = class_result["disease_prediction"] == "Sick"
    probs = class_result.get("probabilities", {})
    milk = regg_result["predicted_milk_yield"]
    selisih = milk - data["Previous_Week_Avg_Yield"]

    p_sick = probs.get("Sick", 0)
    p_healthy = probs.get("Healthy", 0)

    c1, c2, c3 = st.columns(3)
    if sakit:
        c1.metric("Status kesehatan", "Sakit")
    else:
        c1.metric("Status kesehatan", "Sehat")
    c2.metric("Probabilitas sakit", f"{p_sick * 100:.1f}%")
    c3.metric("Estimasi produksi susu", f"{milk:.2f} L",
              delta=f"{selisih:+.2f} L vs minggu lalu")

    p1, p2 = st.columns(2)
    p1.progress(p_healthy, text=f"Sehat: {p_healthy * 100:.1f}%")
    p2.progress(p_sick, text=f"Sakit: {p_sick * 100:.1f}%")
    st.caption("Hasil berasal dari model pada dataset sintetis, bukan diagnosis veteriner tervalidasi.")


# SIDEBAR + API KEY

def get_api_key():
    # 1) dari kolom input di sidebar
    key = st.session_state.get("api_key_input", "").strip()
    if key != "":
        return key

    # 2) dari environment variable / file .env
    for nama in ["GOOGLE_API_KEY", "GEMINI_API_KEY", "GEMINI"]:
        isi = os.environ.get(nama, "").strip()
        if isi != "":
            return isi.strip('"').strip("'")

    # 3) dari st.secrets
    try:
        return st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        return ""


def sidebar_settings():
    with st.sidebar:
        st.divider()
        with st.expander("Pengaturan AI"):
            st.text_input("Gemini API Key", type="password", key="api_key_input",
                          help="Atau isi lewat environment variable GOOGLE_API_KEY.")
            st.text_input("Model Gemini", value=agent.DEFAULT_LLM, key="model_name")
        with st.expander("Sumber data & lisensi"):
            st.markdown(
                "- Wikipedia: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) "
                "dan [GFDL](https://www.gnu.org/licenses/fdl-1.3.html)\n"
                "- [CGIAR Agrifood Research Corpus](https://huggingface.co/datasets/CGIAR/agrifood-research-corpus): "
                "CC BY / CC0 per artikel\n"
                "- [Cattle Health and Feeding Data (Kaggle)]"
                "(https://www.kaggle.com/datasets/shahhet2812/cattle-health-and-feeding-data)\n\n"
                "Rincian lengkap ada di `NOTICE.md` dan `SOURCES.csv`."
            )
        if st.button("Percakapan baru", use_container_width=True):
            st.session_state.messages = []
            st.session_state.thread_id = "streamlit_" + uuid.uuid4().hex[:8]
            st.rerun()


# HALAMAN 1: DASHBOARD

@st.cache_data(show_spinner=False)
def load_dataset_summary():
    milk_csv = agent.BASE_DIR / "global_cattle_milk_yield_prediction_dataset.csv"
    disease_csv = agent.BASE_DIR / "global_cattle_disease_detection_dataset.csv"
    if not milk_csv.exists() or not disease_csv.exists():
        return None

    milk = pd.read_csv(milk_csv, usecols=["Breed", "Feed_Type", "Milk_Yield_L"])
    disease = pd.read_csv(disease_csv, usecols=["Disease_Status"])

    milk_by_feed = milk.groupby("Feed_Type")["Milk_Yield_L"].mean().round(2).sort_values()
    milk_by_breed = milk.groupby("Breed")["Milk_Yield_L"].mean().round(2)

    # Healthy -> Sehat, selain itu -> Sakit
    status = disease["Disease_Status"].apply(lambda x: "Sehat" if x == "Healthy" else "Sakit")
    health = status.value_counts()

    return {"milk_by_feed": milk_by_feed, "milk_by_breed": milk_by_breed, "health": health}


def page_dashboard():
    st.title("Dashboard")
    st.caption("Ringkasan data sapi yang sedang aktif dan hasil prediksinya. "
               "Ubah data di halaman **Prediksi** atau di panel data sapi pada halaman **AI Assistant**.")

    data, class_result, regg_result = get_prediction()

    st.subheader("Hasil prediksi")
    show_result_cards(data, class_result, regg_result)

    st.subheader("Ringkasan data sapi")
    c1, c2, c3, c4 = st.columns(4)

    with c1.container(border=True):
        st.markdown("**Profil**")
        st.write("Ras: " + data["Breed"].replace("_", " "))
        st.write(f"Usia: {data['Age_Months']} bulan")
        st.write(f"Berat: {data['Weight_kg']} kg")
        st.write(f"Paritas: {data['Parity']}")
        st.write(f"Hari laktasi: {data['Days_in_Milk']}")

    with c2.container(border=True):
        st.markdown("**Pakan & aktivitas**")
        st.write("Jenis pakan: " + data["Feed_Type"].replace("_", " "))
        st.write(f"Pakan: {data['Feed_Quantity_kg']} kg")
        st.write(f"Air: {data['Water_Intake_L']} L")
        st.write(f"Memamah biak: {data['Rumination_Time_hrs']} jam")
        st.write(f"Istirahat: {data['Resting_Hours']} jam")

    with c3.container(border=True):
        st.markdown("**Fisiologis & lingkungan**")
        st.write(f"Suhu tubuh: {data['Body_Temperature_C']} °C")
        st.write(f"Detak jantung: {data['Heart_Rate_bpm']} bpm")
        st.write(f"Pernapasan: {data['Respiratory_Rate']} /menit")
        st.write(f"Suhu lingkungan: {data['Ambient_Temperature_C']} °C")
        st.write(f"Kelembapan: {data['Humidity_percent']}%")

    with c4.container(border=True):
        st.markdown("**Vaksinasi**")
        jumlah = 0
        belum = []
        for f in BINARY:
            if data[f] == 1:
                jumlah += 1
            else:
                belum.append(BINARY[f])
        st.metric("Vaksin lengkap", str(jumlah) + " / " + str(len(BINARY)))
        if len(belum) > 0:
            st.caption("Belum: " + ", ".join(belum))
        else:
            st.caption("Semua vaksin sudah diberikan.")

    st.subheader("Perbandingan dengan dataset")
    summary = load_dataset_summary()
    if summary is None:
        st.info("File CSV dataset tidak ditemukan di folder aplikasi, bagian ini dilewati.")
    else:
        rata_breed = summary["milk_by_breed"].get(data["Breed"])
        if rata_breed is not None:
            st.write(f"Rata-rata produksi susu ras **{data['Breed'].replace('_', ' ')}** di dataset: "
                     f"**{rata_breed:.2f} L**, estimasi sapi ini: **{regg_result['predicted_milk_yield']:.2f} L**.")
        kiri, kanan = st.columns(2)
        with kiri:
            st.markdown("**Rata-rata produksi susu per jenis pakan (L)**")
            st.bar_chart(summary["milk_by_feed"], horizontal=True)
        with kanan:
            st.markdown("**Distribusi status kesehatan di dataset**")
            st.bar_chart(summary["health"])

    st.page_link(chat_page, label="Tanya AI Assistant tentang kondisi sapi ini")


# HALAMAN 2: PREDIKSI

def page_prediction():
    st.title("Prediksi Kesehatan & Produksi Susu")
    st.caption("Hasil diperbarui otomatis setiap kali input diubah.")

    data, class_result, regg_result = get_prediction()
    show_result_cards(data, class_result, regg_result)

    st.divider()
    st.subheader("Input karakteristik sapi")
    cow_form()

    st.page_link(chat_page, label="Minta AI Assistant menjelaskan hasil ini")


# HALAMAN 3: AI ASSISTANT (CHAT)

def parse_json(text):
    # kalau bukan JSON, kembalikan teks aslinya
    try:
        return json.loads(text)
    except Exception:
        return text


def show_details(details):
    with st.expander("Detail analisis"):
        t1, t2, t3 = st.tabs(["Prediksi", "Interpretasi Agent 1", "Query & referensi RAG"])

        with t1:
            st.json(details["predictive_result"])

        with t2:
            st.markdown(details["agent_1_result"])

        with t3:
            for q in details["bilingual_queries"]:
                st.json(parse_json(q))

            for r in details["rag_results"]:
                refs = parse_json(r)
                if not isinstance(refs, dict):
                    st.write(refs)
                    continue
                if refs.get("note"):
                    st.warning(refs["note"])

                if refs.get("indonesian_references"):
                    st.markdown("**Referensi Indonesia**")
                    for ref in refs["indonesian_references"]:
                        st.markdown(f"- [{ref['title']}]({ref['url']}) ({ref['source']})")

                if refs.get("english_references"):
                    st.markdown("**Referensi Inggris**")
                    for ref in refs["english_references"]:
                        st.markdown(f"- [{ref['title']}]({ref['url']}) ({ref['source']})")


def page_chat():
    st.title("AI Assistant Sapi Perah")
    st.caption("Tanya soal kesehatan, produksi susu, dan pakan. Setiap pertanyaan memakai data sapi terbaru di bawah.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = "streamlit_" + uuid.uuid4().hex[:8]

    # form data sapi (dilipat biar halaman tidak penuh)
    data, class_result, regg_result = get_prediction()
    with st.expander("Data sapi yang dipakai AI (klik untuk mengubah)"):
        cow_form()

    if class_result["disease_prediction"] == "Sick":
        status = "Sakit"
    else:
        status = "Sehat"
    st.caption(f"{data['Breed'].replace('_', ' ')} · {data['Age_Months']} bulan · {data['Weight_kg']} kg · "
               f"Status: {status} · Estimasi susu: {regg_result['predicted_milk_yield']:.2f} L")

    store, pesan = agent.get_rag_store()
    if store is None:
        st.warning("Knowledge base RAG belum dibuat, jawaban AI tidak akan memuat referensi. "
                   "Jalankan `python build_index.py` satu kali.\n\nDetail: " + pesan)

    # tampilkan riwayat chat
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("details"):
                show_details(message["details"])

    prompt = st.chat_input("Tulis pertanyaan tentang sapi Anda...")

    # saran pertanyaan kalau chat masih kosong
    welcome = st.container()
    if len(st.session_state.messages) == 0:
        with welcome:
            st.info("Halo! Saya AI Assistant untuk sapi perah. Pilih pertanyaan di bawah atau ketik sendiri.")
            for text in SUGGESTIONS:
                if st.button(text, use_container_width=True):
                    prompt = text

    if not prompt:
        return

    welcome.empty()

    api_key = get_api_key()
    if not api_key:
        st.error("API key Gemini belum diisi. Buka **Pengaturan AI** di sidebar, "
                 "atau set environment variable `GOOGLE_API_KEY`.")
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Predictive Tool → Agent 1 → Query → RAG → Agent 2 ..."):
                result = agent.run_cattle_ai_system(
                    user_question=prompt,
                    input_data=data,
                    session_id=st.session_state.thread_id,
                    api_key=api_key,
                    model_name=st.session_state.get("model_name", agent.DEFAULT_LLM),
                )
            jawaban = result["agent_2_result"]
            st.markdown(jawaban)
            show_details(result)
            st.session_state.messages.append({"role": "assistant", "content": jawaban, "details": result})
        except Exception as error:
            st.error(f"Terjadi kesalahan saat menjalankan AI Agent: {error}")
            st.session_state.messages.pop()  # kalau gagal, pertanyaan tidak disimpan


# NAVIGASI
dashboard_page = st.Page(page_dashboard, title="Dashboard", url_path="dashboard")
prediction_page = st.Page(page_prediction, title="Prediksi Kesehatan & Susu", url_path="prediksi")
chat_page = st.Page(page_chat, title="AI Assistant", url_path="chat", default=True)

init_inputs()
current_page = st.navigation([dashboard_page, prediction_page, chat_page])
st.markdown(f"<style>:root {{ --foto: {foto_css(current_page.title)}; }}</style>", unsafe_allow_html=True)
sidebar_settings()
current_page.run()