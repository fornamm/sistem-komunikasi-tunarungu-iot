# Product Requirements Document (PRD)
## Sistem Komunikasi Tunarungu Berbasis Gesture (IoT)

| Atribut | Detail |
|---|---|
| **Nama Project** | Sistem Komunikasi Tunarungu Berbasis Gesture (IoT) |
| **Konteks** | Penelitian Tugas Akhir (PTA) / Skripsi |
| **Versi Dokumen** | 1.0 |
| **Tanggal** | 5 Desember 2026 |
| **Status** | Active Development — Fase 1 Selesai, Menuju Fase 2 (Dataset & ML) |

---

## 1. Ringkasan Eksekutif & Latar Belakang

Penyandang tunarungu dan tunawicara sering mengalami hambatan komunikasi saat mengakses fasilitas pelayanan publik (rumah sakit, loket administrasi, kantor pemerintahan, bank) karena mayoritas petugas layanan tidak menguasai bahasa isyarat (**SIBI — Sistem Isyarat Bahasa Indonesia**).

Project ini membangun **sistem komunikasi asistif real-time** berbasis *Computer Vision*, *Machine Learning*, dan *Internet of Things (IoT)* menggunakan perangkat yang terjangkau (webcam standar + komputer/mini-PC) agar pengguna tunarungu dapat menyampaikan pesan isyarat yang langsung diterjemahkan menjadi teks, suara (*Text-to-Speech*), dan notifikasi real-time di layar petugas.

---

## 2. Tujuan & Sasaran Penelitian

1. **Tujuan Fungsional**: Menerjemahkan gestur tangan SIBI (Abjad, Kata Dasar, dan Kalimat) secara real-time melalui webcam dan mengirimkannya ke aplikasi petugas via MQTT.
2. **Tujuan Aksesibilitas**: Menyediakan fitur darurat (*Emergency Alert*), output suara offline (*TTS*), serta komunikasi dua arah (konfirmasi/balasan petugas) untuk memperjelas interaksi.
3. **Tujuan Akademis (Skripsi)**: Membandingkan performa deteksi **Rule-based vs Machine Learning (MLP, Random Forest, SVM)** secara objektif menggunakan dataset nyata, serta mengukur *end-to-end latency* dan FPS sistem.

---

## 3. Target Pengguna (*Personas*)

| Persona | Kebutuhan Utama | Konteks Penggunaan |
|---|---|---|
| **Penyandang Tunarungu (Pengirim)** | Menyampaikan huruf, kata dasar, kalimat, atau sinyal darurat tanpa mengetik; mendapat umpan balik visual yang jelas. | Di depan loket pelayanan umum yang dilengkapi kamera + layar monitor. |
| **Petugas Layanan Publik (Penerima)** | Membaca terjemahan pesan secara real-time, melihat riwayat komunikasi, merespons cepat saat kondisi darurat, dan mengirim konfirmasi balik. | Di meja/komputer petugas (terhubung lewat jaringan MQTT). |
| **Peneliti / Pengembang** | Merekam dataset nyata, melatih & membandingkan model ML, serta menghasilkan laporan dan grafik evaluasi untuk skripsi. | Lingkungan lab / pengembangan lokal. |

---

## 4. Ruang Lingkup (*Scope*)

### In-Scope (Dalam Cakupan)
- Deteksi 24 huruf abjad statis SIBI (`A–Y`, kecuali `J` dan `Z`).
- Deteksi 15 kata dasar layanan publik (`HALO`, `MAAF`, `TOLONG`, `TERIMA KASIH`, `TIDAK`, `OKE`, `CINTA`, `SAKIT`, `DOKTER`, `OBAT`, `ANTRIAN`, `DARURAT`, `PERMISI`, `BANTUAN`, `TUNGGU`).
- Mode penyusunan kalimat (`SPASI`, `HAPUS`, `KIRIM`) dengan *dwell time*.
- Deteksi sinyal **Emergency** (kepalan penuh 3× dalam 5 detik, berbasis *edge-trigger*).
- Deteksi hybrid: **Machine Learning** (prioritas saat model data nyata tersedia) + **Rule-based** (*fallback* yang *scale-* dan *handedness-invariant*).
- Transmisi IoT real-time via **MQTT** (`cam_sensor.py` ↔ `petugas_app.py`).
- Output suara lokal offline (**pyttsx3**) dan logging lokal (**SQLite3**).
- Pipeline riset lengkap: `collect_dataset.py` → `train_model.py` → `test_ml_pipeline.py` → `evaluation.py`.

### Out-of-Scope / Rencana Pengembangan Lanjutan
- Gestur dinamis `J` dan `Z` serta kalimat berbasis gerakan dua tangan (*motion/sequence tracking* — masuk Fase 4 sebagai fitur opsional).
- Penerjemahan bahasa isyarat non-manual (ekspresi wajah / gerak bibir).
- Deployment aplikasi mobile (Android/iOS).

---

## 5. Arsitektur Sistem

```mermaid
flowchart LR
    User["Pengguna Tunarungu"] --> Cam["Webcam (OpenCV)"]
    Cam --> MP["MediaPipe Hands\n(21 Landmark 3D)"]
    MP --> Norm["Normalisasi Koordinat\n(Wrist Origin + Scale)"]
    Norm --> Engine["gesture_engine.py\nHybrid ML + Rule-based"]
    Engine -->|"Suara Lokal"| TTS["pyttsx3 (Offline TTS)"]
    Engine -->|"Log Sesi"| DB1["SQLite\nlogs/history.db"]
    Engine -->|"MQTT Publish"| Broker["MQTT Broker\n(HiveMQ / Local Mosquitto)"]
    Broker -->|"MQTT Subscribe"| Petugas["petugas_app.py\nGUI Petugas"]
    Petugas -->|"Log Pesan"| DB2["SQLite\nlogs/petugas_history.db"]
    Petugas -.->|"Fase 3: Balasan / Konfirmasi"| Broker
```

---

## 6. Functional Requirements (FR)

| ID | Fitur | Deskripsi Kebutuhan | Status |
|---|---|---|---|
| **FR-01** | Deteksi Abjad SIBI | Mengenali 24 huruf statis (`A–Y`) baik tangan kanan maupun kiri, dengan hasil konsisten pada berbagai jarak kamera. | ✅ Rule-based selesai; ⏳ ML menunggu dataset nyata |
| **FR-02** | Deteksi Kata Dasar | Mengenali 15 kata layanan publik yang saling lepas (*mutually exclusive*). | ✅ Selesai (Rule-based) |
| **FR-03** | Mode Penyusun Kalimat | Merangkai huruf ke buffer dengan *dwell time* (`1200 ms`), kontrol gestur `SPASI` (5 jari), `HAPUS` (kepalan penuh), `KIRIM` (telunjuk + kelingking), plus tombol GUI manual. | ✅ Selesai |
| **FR-04** | Sinyal Darurat (Emergency) | Kepalan penuh 3× (transisi baru) dalam 5 detik memicu pengiriman pesan darurat ke topik MQTT emergency, TTS darurat, dan banner peringatan di sisi petugas. | ✅ Selesai (edge-trigger + cooldown) |
| **FR-05** | Komunikasi MQTT & Offline Fallback | Publikasi & langganan otomatis ke broker MQTT dengan indikator status dinamis; jika internet terputus, aplikasi tetap berjalan lokal (TTS + SQLite). | ✅ Selesai |
| **FR-06** | Aplikasi Petugas | Menampilkan gestur/kalimat terkini, alert darurat visual (+ bunyi pada Fase 3), tombol "Dipahami", dan riwayat pesan dengan timestamp. | ✅ Inti selesai; ⏳ Alarm bunyi & 2-arah di Fase 3 |
| **FR-07** | Pipeline Dataset & ML | Tool perekaman dataset nyata (`collect_dataset.py`) dan training otomatis komparasi 3 model (MLP, RF, SVM) dengan 5-fold CV & confusion matrix (`train_model.py`). | ✅ Siap dipakai |
| **FR-08** | Evaluasi Lengkap Skripsi | Script `evaluation.py` untuk menguji akurasi Rule-based vs ML, inference time, FPS, dan end-to-end latency MQTT ke folder `results/`. | ⏳ Direncanakan (Fase 2) |
| **FR-09** | Komunikasi 2 Arah | Petugas dapat mengirim status "Dipahami" atau balasan cepat kembali ke layar pengguna tunarungu via MQTT. | ⏳ Direncanakan (Fase 3) |

---

## 7. Non-Functional Requirements (NFR)

| Aspek | Target | Catatan Pengukuran |
|---|---|---|
| **Akurasi Model ML** | ≥ 90% (*Test Accuracy* & 5-Fold CV) | Diukur via `train_model.py` & `evaluation.py` pada dataset nyata (≥ 100 sampel/kelas). |
| **Responsivitas / FPS** | ≥ 15 FPS pada CPU standar (tanpa GPU diskrit) | Diukur rata-rata frame time di loop OpenCV + MediaPipe. |
| **Inference Latency** | < 50 ms per frame (normalisasi + prediksi ML/Rule) | Diukur via `time.perf_counter()` di `evaluation.py`. |
| **End-to-End MQTT Latency** | < 500 ms pada jaringan normal | Diukur selisih timestamp publish vs receive (Fase 2/3). |
| **Stabilitas Prediksi** | Minim *flickering* antar frame | Menggunakan *temporal smoothing* / *majority voting* (Fase 2). |
| **Maintainability** | Modular, konfigurasi terpusat, unit test otomatis | Terpisah antara `config.py`, `gesture_engine.py`, GUI, dan `test_rules.py`. |

---

## 8. Spesifikasi Protokol MQTT & Skema Data

### Topik MQTT
| Topik | Arah | Deskripsi |
|---|---|---|
| `pta/tunarungu/cam_sensor` | `cam_sensor` → `petugas_app` | Gestur tunggal / kata dasar |
| `pta/tunarungu/cam_sensor/kalimat` | `cam_sensor` → `petugas_app` | Kalimat lengkap yang dikirim |
| `pta/tunarungu/cam_sensor/emergency` | `cam_sensor` → `petugas_app` | Sinyal darurat prioritas tinggi |
| `pta/tunarungu/petugas/balasan` *(Fase 3)* | `petugas_app` → `cam_sensor` | Konfirmasi "Dipahami" / balasan cepat petugas |

### Skema SQLite
- **`logs/history.db`** (Sisi Tunarungu):
  - `history(id, timestamp, gesture, mode, confidence, source)`
  - `kalimat_history(id, timestamp, kalimat, mode)`
- **`logs/petugas_history.db`** (Sisi Petugas):
  - `pesan_masuk(id, timestamp, jenis, isi, confirmed)`

---

## 9. Roadmap & Checklist Progres

### Fase 1 — Pondasi, Perbaikan Bug Kritis, & Dokumentasi (✅ Selesai)
- [x] Pembersihan file duplikat & standarisasi path via `config.py`
- [x] Perbaikan *scale-invariance* & *handedness-invariance* pada `gesture_engine.py`
- [x] Perbaikan bug `H` tertelan `V`, konflik `KIRIM` vs `F`, dan kelengkapan 15 kata dasar
- [x] Perbaikan bug emergency per-frame → *edge-trigger*, typo UI, dan status MQTT dinamis di `cam_sensor.py`
- [x] Perbaikan bug tombol huruf `A` & label `TAB` di `collect_dataset.py`
- [x] Perluasan unit test (`test_rules.py` — seluruh 24 huruf, 15 kata, special, regresi)
- [x] Penyusunan `docs/PRD.md` & `docs/PANDUAN_GESTURE_ABJAD_SIBI.md`
- [x] Inisialisasi Git repository & push ke GitHub

### Fase 2 — Pengumpulan Dataset Nyata, Training ML, & Evaluasi Skripsi (⏳ Berikutnya)
- [ ] Perekaman dataset nyata SIBI (minimal 100 sampel/kelas × 27 label = ≥ 2.700 sampel)
- [ ] Penambahan fitur sudut sendi (*joint angles*) & augmentasi data di `train_model.py`
- [ ] Penambahan *temporal smoothing* (majority voting 5–7 frame) di `gesture_engine.py`
- [ ] Training & penyimpanan model nyata terbaik ke `models/`
- [ ] Pembuatan `evaluation.py` (perbandingan Rule-based vs MLP vs RF vs SVM + FPS + latency)

### Fase 3 — Peningkatan UX & Komunikasi 2 Arah
- [ ] Komunikasi 2 arah: balasan cepat & konfirmasi "Dipahami" dari `petugas_app.py` ke `cam_sensor.py`
- [ ] Progress bar *dwell time* & indikator confidence ML di layar `cam_sensor.py`
- [ ] Bunyi alarm darurat & load riwayat SQLite saat startup di `petugas_app.py`
- [ ] Migrasi payload MQTT ke format JSON (mendukung timestamp latency & multi-loket)

### Fase 4 — Penguatan Skripsi & Fitur Opsional
- [ ] Eksperimen deteksi gestur dinamis **`J` dan `Z`** (*trajectory/sequence*)
- [ ] Dukungan konfigurasi broker private/lokal (`.env` + TLS/auth opsional)
- [ ] Uji coba langsung dengan pengguna/evaluator & finalisasi bahan demo sidang
