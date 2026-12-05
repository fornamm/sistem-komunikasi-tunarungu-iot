# 🤟 Sistem Komunikasi Tunarungu Berbasis Gesture (IoT)

Sistem komunikasi asistif untuk penyandang tunarungu menggunakan deteksi gestur tangan via webcam lokal. Dirancang untuk mempermudah komunikasi antara penyandang tunarungu dengan masyarakat awam/petugas di fasilitas pelayanan umum (rumah sakit, kantor pelayanan, dll).

---

## 📋 Deskripsi Sistem

Sistem ini mendeteksi gestur tangan pengguna melalui webcam menggunakan **MediaPipe Hands (21 landmark)**, mengklasifikasikannya sebagai huruf, kata dasar, atau kalimat dalam **Sistem Isyarat Bahasa Indonesia (SIBI)** menggunakan pendekatan hybrid (**Machine Learning + Rule-based**), kemudian mengirimkan hasilnya secara real-time kepada petugas melalui protokol **MQTT**. Sistem juga dilengkapi fitur **Text-to-Speech (offline)** dan pencatatan riwayat ke **SQLite**.

### Alur Sistem
```text
[Tunarungu] → Webcam → MediaPipe (21 Landmark) → Normalisasi Koordinat
    → gesture_engine.py (ML + Rule-based) → MQTT Publish → [Petugas App]
                                          ↘ TTS (suara) + SQLite Log
```

---

## 📚 Dokumentasi Project

- 📄 **Product Requirements Document (PRD)**: [docs/PRD.md](docs/PRD.md)
- 🖐️ **Panduan Belajar Abjad SIBI (A–Z) & SOP Dataset**: [docs/PANDUAN_GESTURE_ABJAD_SIBI.md](docs/PANDUAN_GESTURE_ABJAD_SIBI.md)

---

## 🗂️ Struktur Folder

```text
Project/
├── config.py                   ← Konfigurasi terpusat (path, MQTT, threshold, label)
├── gesture_engine.py           ← Mesin deteksi gestur (normalisasi, rule-based, ML)
├── cam_sensor.py               ← Aplikasi utama sisi tunarungu (GUI + kamera + MQTT + TTS)
├── petugas_app.py              ← Aplikasi penerima sisi petugas (GUI + MQTT + log)
├── collect_dataset.py          ← Tool rekam dataset gestur nyata
├── train_model.py              ← Training & komparasi model ML (MLP, RF, SVM)
├── generate_dummy_dataset.py   ← Generator dataset sintetis (khusus development/testing)
├── test_ml_pipeline.py         ← Verifikasi file & inferensi model ML
├── test_rules.py               ← Unit test komprehensif rule-based & pipeline
├── requirements.txt            ← Daftar library Python
├── README.md                   ← Dokumentasi utama
│
├── docs/                       ← Dokumentasi spesifikasi & panduan
│   ├── PRD.md
│   └── PANDUAN_GESTURE_ABJAD_SIBI.md
│
├── models/                     ← Model ML terlatih (dikecualikan dari git)
│   ├── gesture_model.pkl
│   ├── gesture_scaler.pkl
│   └── label_encoder.pkl
│
├── data/                       ← Dataset gestur (dikecualikan dari git)
│   └── dataset.csv
│
├── logs/                       ← Database SQLite riwayat komunikasi (dikecualikan dari git)
│   ├── history.db
│   └── petugas_history.db
│
└── results/                    ← Output grafik & laporan evaluasi model
```

---

## ⚙️ Instalasi

### Prasyarat
- Python 3.11.x
- Webcam (built-in atau eksternal)
- Koneksi internet (untuk MQTT broker publik HiveMQ; aplikasi tetap berjalan offline untuk TTS & log lokal)

### Langkah Instalasi
```bash
# 1. Clone repository
git clone <repo-url>
cd Project

# 2. (Opsional) Buat virtual environment
python -m venv venv
venv\Scripts\activate   # Windows

# 3. Install semua dependensi
pip install -r requirements.txt
```

---

## 🚀 Cara Menjalankan

### Mode Normal (Tunarungu → Petugas)
Jalankan kedua aplikasi secara bersamaan di dua terminal berbeda:

**Terminal 1 — Sisi Tunarungu:**
```bash
python cam_sensor.py
```

**Terminal 2 — Sisi Petugas:**
```bash
python petugas_app.py
```

### Alur Pengembangan ML (Dataset Nyata)
```bash
# 1. Rekam dataset gestur nyata (A-Z / []\ pilih label, SPACE manual, TAB auto, ESC selesai)
python collect_dataset.py

# 2. Latih & bandingkan model ML (MLP, Random Forest, SVM)
python train_model.py

# 3. Verifikasi pipeline model
python test_ml_pipeline.py

# 4. Jalankan aplikasi (ML otomatis aktif bila dilatih dari data nyata)
python cam_sensor.py
```

---

## 🖐️ Gesture yang Didukung

### Mode Abjad (SIBI)
| Status | Huruf |
|---|---|
| ✅ Didukung (24 huruf statis) | `A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y` |
| ⏳ Gesture Dinamis (Fase lanjutan) | `J, Z` (membutuhkan *motion/trajectory tracking*) |

### Mode Kata Dasar (15 Kata)
`HALO`, `MAAF`, `TOLONG`, `TERIMA KASIH`, `TIDAK`, `OKE`, `CINTA`, `SAKIT`, `DOKTER`, `OBAT`, `ANTRIAN`, `DARURAT`, `PERMISI`, `BANTUAN`, `TUNGGU`

### Mode Kalimat
Menyusun kalimat huruf demi huruf dengan jeda *dwell time* (`1200 ms`) dan 3 gestur kontrol yang tidak bentrok dengan abjad:
- ✋ **SPASI** — semua 5 jari terbuka lurus
- ✊ **HAPUS** — kepalan penuh dengan ibu jari masuk ke dalam kepalan
- 🤘 **KIRIM** — telunjuk + kelingking lurus, ibu jari dilipat

### Fitur Emergency 🚨
Kepalan penuh (ibu jari ke dalam) dilakukan **3× dalam 5 detik** → otomatis mengirim pesan darurat ke petugas via MQTT dan memicu peringatan visual.

---

## 📡 Konfigurasi MQTT

| Parameter | Nilai |
|---|---|
| Broker | `broker.hivemq.com` |
| Port | `1883` |
| Topik Gestur | `pta/tunarungu/cam_sensor` |
| Topik Kalimat | `pta/tunarungu/cam_sensor/kalimat` |
| Topik Emergency | `pta/tunarungu/cam_sensor/emergency` |

> ⚠️ Broker HiveMQ adalah public broker (tanpa enkripsi). Untuk skenario produksi, gunakan broker private (mis. Mosquitto) dengan autentikasi & TLS.

---

## 🧪 Testing

```bash
# Unit test rule-based, normalisasi, dan pipeline deteksi (24 huruf, 15 kata, kontrol kalimat)
python test_rules.py

# Verifikasi model ML setelah training
python test_ml_pipeline.py
```

---

## 🔧 Teknologi yang Digunakan

| Komponen | Teknologi |
|---|---|
| Hand Tracking | MediaPipe Hands (21 landmark) |
| Machine Learning | Scikit-learn (MLP, Random Forest, SVM) |
| GUI | Python Tkinter |
| Komunikasi IoT | MQTT (`paho-mqtt`) |
| Text-to-Speech | `pyttsx3` (offline) |
| Database Log | SQLite3 |
| Image Processing | OpenCV + Pillow |

---

## 👨‍💻 Pengembangan

Project ini dikembangkan sebagai **Penelitian Tugas Akhir (PTA) / Skripsi** untuk membantu komunikasi antara penyandang tunarungu dengan masyarakat awam/petugas di fasilitas pelayanan umum melalui pengenalan gestur tangan berbasis *Computer Vision* dan *IoT*.
