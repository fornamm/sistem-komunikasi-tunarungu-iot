# 🤟 Panduan Dasar Gesture Abjad SIBI (A–Z) & SOP Perekaman Dataset

Dokumen ini disusun sebagai **panduan belajar mandiri** bahasa isyarat Abjad **SIBI (Sistem Isyarat Bahasa Indonesia)** sekaligus **acuan standar posisi tangan** saat merekam dataset menggunakan `collect_dataset.py` untuk proyek *Sistem Komunikasi Tunarungu Berbasis Gesture (IoT)*.

---

## 1. Prinsip Dasar Sebelum Mulai

1. **Gunakan satu tangan** (disarankan tangan dominan, misalnya tangan kanan; sistem sudah mendukung cermin/tangan kiri).
2. **Arahkan telapak tangan menghadap ke kamera** (kecuali huruf arah samping/bawah: `G`, `H`, `P`, `Q`).
3. **Jaga tangan tetap berada di tengah bingkai kamera** pada jarak sekitar **40–70 cm** dengan pencahayaan terang dan latar belakang tidak terlalu ramai.
4. **Pastikan 21 titik skeleton MediaPipe muncul stabil** sebelum menahan atau merekam gestur.

---

## 2. Pengelompokan 26 Abjad SIBI (Mudah Dihafal)

Pelajari dari kelompok yang paling kontras dulu (**Kelompok 2 → 1 → 3 → 4 → 5**).

### Kelompok 1 — Bentuk Kepalan (6 Huruf: `A`, `E`, `M`, `N`, `S`, `T`)
Keempat jari (telunjuk, tengah, manis, kelingking) dilipat. **Kunci pembedanya adalah posisi ibu jari:**

| Huruf | Posisi 4 Jari Utama | Posisi Ibu Jari (Kunci) | Tips Agar Tidak Tertukar |
|---|---|---|---|
| **A** | Mengepal rapat ke telapak | **Lurus ke atas** menempel di sisi samping telunjuk | Jangan taruh jempol di depan jari (itu `S`). |
| **S** | Mengepal rapat | **Melintang di depan** jari-jari yang mengepal | Jempol jelas menutupi depan jari telunjuk–tengah. |
| **E** | Ditekuk melengkung (ujung jari menghadap bawah) | **Dilipat di bawah** ujung keempat jari (di luar kepalan) | Jangan masukkan jempol jauh ke dalam kepalan (itu `HAPUS`/Darurat). |
| **T** | Mengepal | **Menyelip di antara telunjuk & jari tengah** (ujung jempol menyembul) | Hanya 1 jari (telunjuk) yang menutupi pangkal jempol. |
| **N** | Mengepal | **Menyelip di bawah 2 jari** (telunjuk & tengah) | Ujung jempol menyembul di antara jari tengah & manis. |
| **M** | Mengepal | **Menyelip di bawah 3 jari** (telunjuk, tengah, manis) | Ujung jempol menyembul di antara jari manis & kelingking. |

---

### Kelompok 2 — Jari Lurus ke Atas (10 Huruf: `B`, `D`, `F`, `I`, `K`, `L`, `U`, `V`, `W`, `Y`)
Kelompok paling mudah dikenali oleh mata maupun kamera:

| Huruf | Bentuk Tangan | Tips Praktik |
|---|---|---|
| **B** | **4 jari lurus rapat ke atas**, ibu jari dilipat ke tengah telapak | Rapatkan keempat jari; jangan buka jempol (itu `SPASI`). |
| **D** | **Hanya telunjuk lurus ke atas**; jempol + 3 jari lain membentuk lingkaran kecil | Pastikan ibu jari tidak membuka lurus (itu `L`). |
| **F** | **Ujung jempol + telunjuk bertemu membentuk lingkaran (👌)**; 3 jari lain (tengah, manis, kelingking) lurus terbuka | Rapatkan ujung jempol & telunjuk dengan jelas. |
| **I** | **Hanya kelingking lurus ke atas**; 3 jari lain mengepal, jempol di depan | Jangan membuka jempol (itu `Y`). |
| **Y** | **Ibu jari + kelingking lurus terbuka** (pose telepon / 🤙); 3 jari tengah lipat | Rentangkan jempol & kelingking dengan jelas. |
| **L** | **Ibu jari + telunjuk lurus membentuk sudut 90° ("L")**; 3 jari lain lipat | Pastikan sudut antara jempol dan telunjuk lebar. |
| **U** | **Telunjuk + tengah lurus & RAPAT** ke atas; manis, kelingking, jempol lipat | Tempelkan rapat telunjuk & jari tengah. |
| **V** | **Telunjuk + tengah lurus & RENGGANG** membentuk huruf **"V"** (✌️) | Pisahkan telunjuk & jari tengah cukup lebar agar beda dari `U`. |
| **W** | **3 jari (telunjuk + tengah + manis) lurus terbuka** membentuk **"W"** | Kelingking ditahan oleh ibu jari di bawah. |
| **K** | Seperti `V` (telunjuk & tengah lurus sedikit renggang), tetapi **ibu jari menempel di antara pangkal/tengah kedua jari tersebut** | Arahkan ujung jempol naik menyentuh sela jari telunjuk–tengah. |

---

### Kelompok 3 — Bentuk Melengkung, Kait, & Silang (4 Huruf: `C`, `O`, `R`, `X`)

| Huruf | Bentuk Tangan | Tips Praktik |
|---|---|---|
| **C** | Semua jari dan ibu jari melengkung terbuka membentuk huruf **"C"** | Miringkan sedikit tangan (~30°) agar lekukan "C" terlihat jelas di kamera. |
| **O** | Semua ujung jari bertemu dengan ujung ibu jari membentuk bulatan **"O"** | Pastikan semua ujung jari saling mendekat membentuk lingkaran penuh. |
| **R** | Telunjuk & jari tengah lurus ke atas lalu **disilangkan** | Silangkan jari tengah di belakang/depan telunjuk hingga posisi ujungnya bertukar. |
| **X** | **Telunjuk ditekuk setengah seperti kait/pancing**; jari lain mengepal | Fokuskan lengkungan kait pada sendi atas telunjuk. |

---

### Kelompok 4 — Arah Samping & Bawah (4 Huruf: `G`, `H`, `P`, `Q`)

| Huruf | Bentuk Tangan | Tips Praktik |
|---|---|---|
| **G** | **Telunjuk lurus menunjuk ke samping (horizontal)** sejajar dengan ibu jari | Bayangkan gerakan mencubit tipis secara mendatar ke samping. |
| **H** | **Telunjuk + jari tengah lurus rapat menunjuk ke samping (horizontal)** | Seperti `U`, tetapi diputar 90° ke samping sejajar bahu. |
| **P** | Bentuk tangan persis seperti **`K`**, tetapi **diarahkan ke bawah** | Jari tengah menunjuk ke bawah, telunjuk agak mendatar/turun, jempol di antara keduanya. |
| **Q** | Bentuk tangan persis seperti **`G`**, tetapi **diarahkan ke bawah** | Telunjuk dan ibu jari menunjuk ke bawah seperti mencubit ke bawah. |

---

### Kelompok 5 — Huruf Dinamis / Bergerak (2 Huruf: `J`, `Z`)
*(Catatan: pada versi sistem saat ini, `J` dan `Z` belum masuk deteksi statis karena membutuhkan pelacakan lintasan gerak / motion tracking)*

| Huruf | Gerakan |
|---|---|
| **J** | Mulai dari posisi **`I`** (kelingking lurus), lalu gerakkan ujung kelingking melengkung ke bawah dan memutar naik membentuk lintasan huruf **"J"**. |
| **Z** | Mulai dari telunjuk lurus (`D`), lalu gambar huruf **"Z"** di udara (geser kanan → tarik diagonal ke kiri bawah → geser kanan). |

---

## 3. Gesture Kontrol Kalimat & Darurat (Khusus Aplikasi Ini)

Selain 24 huruf statis, sistem menyediakan 3 gestur kontrol pada **Mode Kalimat** yang dirancang **0% bentrok** dengan abjad `A–Y`:

| Kontrol | Pose Tangan | Fungsi |
|---|---|---|
| **SPASI** | ✋ **Semua 5 jari terbuka lurus** | Menambahkan spasi ke buffer kalimat |
| **HAPUS** | ✊ **Kepalan penuh dengan ibu jari masuk ke dalam kepalan** | Menghapus 1 karakter terakhir |
| **KIRIM** | 🤘 **Telunjuk + kelingking lurus, ibu jari & jari tengah/manis dilipat** | Mengirim kalimat via MQTT + TTS |
| **DARURAT (Emergency)** | 🚨 **Kepalan penuh (ibu jari ke dalam) dilakukan 3× dalam 5 detik** | Mengirim alert darurat ke aplikasi petugas |

---

## 4. Ringkasan Pasangan Huruf yang Sering Tertukar

| Pasangan Mirip | Pembeda Utama di Kamera |
|---|---|
| **`A` vs `S` vs `E` vs `HAPUS`** | `A` = jempol tegak di samping; `S` = jempol melintang di depan jari; `E` = jempol lipat di luar bawah jari; `HAPUS` = jempol masuk ke dalam kepalan. |
| **`M` vs `N` vs `T`** | Jumlah jari yang menutupi jempol: `T` (1 jari), `N` (2 jari), `M` (3 jari). |
| **`U` vs `V` vs `R` vs `K`** | `U` = rapat; `V` = renggang; `R` = menyilang; `K` = jempol menyelip di tengah sela jari. |
| **`G` vs `H` vs `P` vs `Q`** | `G`/`H` arah **horizontal** (1 jari vs 2 jari); `Q`/`P` arah **ke bawah** (1 jari vs 2 jari + jempol). |
| **`D` vs `L`**, **`I` vs `Y`** | Posisi **ibu jari**: lipat (`D`, `I`) vs terbuka lurus (`L`, `Y`). |
| **`F` vs `KIRIM`** | `F` = lingkaran jempol+telunjuk dengan 3 jari lurus (👌); `KIRIM` = telunjuk + kelingking lurus, jempol lipat (🤘). |

---

## 5. SOP Perekaman Dataset Nyata (`collect_dataset.py`)

Saat Anda sudah hafal posisi tangan di atas dan siap merekam dataset nyata untuk training Machine Learning:

1. **Jalankan perekam**:
   ```bash
   python collect_dataset.py
   ```
2. **Kontrol keyboard**:
   - Tekan **`A`–`Z`** untuk memilih label huruf (tidak perlu Caps Lock).
   - Tekan **`[`** untuk `SPASI`, **`]`** untuk `HAPUS`, **`\`** untuk `KIRIM`.
   - Tekan **`SPACE`** untuk merekam 1 frame manual, atau **`TAB`** untuk mengaktifkan/mematikan mode **AUTO** (merekam otomatis tiap 300 ms hingga mencapai 100 sampel).
   - Tekan **`ESC`** untuk selesai dan melihat ringkasan jumlah sampel per label.
3. **Tips Kualitas Dataset Skripsi (Target ≥ 100 sampel/label)**:
   - Jangan diam di satu titik saja saat auto-record: geser sedikit jarak tangan (dekat/sedang/agak jauh) dan miringkan sudut tangan ±10–15° agar model ML memiliki generalisasi yang kuat.
   - Jika memungkinkan, libatkan **2–3 orang berbeda** atau pencahayaan berbeda agar model tidak *overfit* pada satu bentuk tangan saja.
4. **Checklist Latihan & Perekaman**:
   - [ ] Kelompok 2: `B`, `D`, `F`, `I`, `K`, `L`, `U`, `V`, `W`, `Y`
   - [ ] Kelompok 1: `A`, `E`, `M`, `N`, `S`, `T`
   - [ ] Kelompok 3: `C`, `O`, `R`, `X`
   - [ ] Kelompok 4: `G`, `H`, `P`, `Q`
   - [ ] Kontrol Kalimat: `SPASI`, `HAPUS`, `KIRIM`
