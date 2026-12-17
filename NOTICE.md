# Sumber Data dan Lisensi

Proyek ini (AI Assistant Sapi Perah) memakai tiga sumber data pihak ketiga.
Lisensi masing-masing sumber tetap berlaku untuk data tersebut.
Daftar lengkap artikel yang dipakai di knowledge base RAG ada di `SOURCES.csv`
(judul, URL, bahasa, lisensi, dan tahun tiap artikel).

## 1. Wikipedia (knowledge base RAG)

- Isi: 20 artikel Wikipedia bahasa Inggris dan 12 artikel Wikipedia bahasa Indonesia.
- Lisensi: [Creative Commons Attribution-ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
  (CC BY-SA 3.0) dan [GNU Free Documentation License](https://www.gnu.org/licenses/fdl-1.3.html) (GFDL).
  Sebagian teks mungkin hanya tersedia di bawah lisensi Creative Commons.
  Teks yang ditulis penulis tertentu bisa memakai lisensi tambahan atau berstatus public domain.
- Informasi hak cipta: https://dumps.wikimedia.org/legal.html
- Ketentuan penggunaan: https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use
- Perubahan yang dilakukan: teks dipotong menjadi chunk (`build_index.py`) dan diubah
  menjadi vektor embedding (ChromaDB). Folder `rag/cattle_chroma_db/`
  dan file `rag/cattle_all_articles.json` memuat atau diturunkan dari teks Wikipedia,
  sehingga bagian Wikipedia di dalamnya tetap berlisensi CC BY-SA 3.0 / GFDL
  (ShareAlike: turunannya harus dibagikan dengan lisensi yang sama).

Sitasi:

```
@ONLINE{wikidump,
    author = "Wikimedia Foundation",
    title  = "Wikimedia Downloads",
    url    = "https://dumps.wikimedia.org"
}
```

## 2. CGIAR Agrifood Research Corpus (knowledge base RAG)

- Isi: 557 artikel penelitian. Menurut metadata di `rag/cattle_all_articles.json`,
  556 artikel berlisensi CC BY dan 1 artikel berlisensi CC0.
  Lisensi dan URL (handle) tiap artikel ada di `SOURCES.csv`.
- Sumber: https://huggingface.co/datasets/CGIAR/agrifood-research-corpus
- Perubahan yang dilakukan: sama seperti Wikipedia, yaitu dipotong menjadi chunk dan dibuat embedding.
- Kredit: Disiapkan sebagai bagian dari
  [Generative AI for Agriculture (GAIA)](https://www.ifpri.org/project/generative-ai-for-agriculture-gaia/),
  didanai oleh Gates Foundation dan UK International Development (FCDO),
  menggunakan metadata konten dari [GARDIAN](https://gardian.cgiar.org/) dan kontribusi teknis
  dari [SCiO](https://scio.systems/), dengan kolaborasi CGIAR/IFPRI.
  Hasil penelitian tetap menjadi milik pembuat dan repositori aslinya.
  Mohon sitasi karya aslinya selain korpus ini.

Sitasi:

```bibtex
@misc{agrifood_research_corpus,
  title  = {Agrifood Research Corpus},
  author = {CGIAR Generative AI for Agriculture (GAIA) project},
  year   = {2026},
  url    = {https://huggingface.co/datasets/CGIAR/agrifood-research-corpus}
}
```

## 3. Cattle Health and Feeding Data (Kaggle)

- Sumber: https://www.kaggle.com/datasets/shahhet2812/cattle-health-and-feeding-data
- Pembuat: shahhet2812
- Dipakai untuk: melatih model prediksi kesehatan dan produksi susu
  (`global_cattle_disease_detection_dataset.csv`,
  `global_cattle_milk_yield_prediction_dataset.csv`, dan `saved_models/`).
- Lisensi: **TODO, isi sesuai kolom "License" di halaman Kaggle di atas.**
  Saya tidak bisa membaca halaman itu otomatis. Kalau lisensinya melarang
  redistribusi, jangan sertakan file CSV saat mengunggah proyek ke GitHub atau tempat publik.
- Halaman Kaggle menandai dataset ini sebagai data sintetis.

## Catatan

- Hasil prediksi berasal dari model yang dilatih pada data sintetis dan bukan diagnosis veteriner.
- Lisensi kode proyek ini (`agent.py`, `app.py`, `build_index.py`) belum ditentukan.
  Kalau mau dibagikan, tambahkan file `LICENSE` sendiri (misalnya MIT).
  Lisensi itu hanya berlaku untuk kode, bukan untuk data pihak ketiga di atas.
