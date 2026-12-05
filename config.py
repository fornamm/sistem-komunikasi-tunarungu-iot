# ============================================================
# config.py — Konfigurasi terpusat
# Semua path, parameter MQTT, dan konstanta sistem ada di sini.
# Import dari file lain: from config import *
# ============================================================

import os

# ── Direktori ────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
DATA_DIR    = os.path.join(BASE_DIR, "data")
LOGS_DIR    = os.path.join(BASE_DIR, "logs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Buat folder jika belum ada
for _d in [MODELS_DIR, DATA_DIR, LOGS_DIR, RESULTS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ── Path file ────────────────────────────────────────────────
DATASET_PATH  = os.path.join(DATA_DIR,   "dataset.csv")
MODEL_PATH    = os.path.join(MODELS_DIR, "gesture_model.pkl")
SCALER_PATH   = os.path.join(MODELS_DIR, "gesture_scaler.pkl")
ENCODER_PATH  = os.path.join(MODELS_DIR, "label_encoder.pkl")
DB_PATH       = os.path.join(LOGS_DIR,   "history.db")
DB_PETUGAS    = os.path.join(LOGS_DIR,   "petugas_history.db")

# ── MQTT ─────────────────────────────────────────────────────
MQTT_BROKER        = "broker.hivemq.com"
MQTT_PORT          = 1883
MQTT_TOPIC_GESTURE = "pta/tunarungu/cam_sensor"
MQTT_TOPIC_KALIMAT = "pta/tunarungu/cam_sensor/kalimat"
MQTT_TOPIC_EMERG   = "pta/tunarungu/cam_sensor/emergency"
MQTT_KEEPALIVE     = 60

# ── Parameter Deteksi ────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.85   # Minimum confidence ML untuk diterima
DWELL_TIME_MS        = 1200   # Jeda (ms) sebelum huruf dikunci ke buffer
MAX_HANDS            = 1
MIN_DETECTION_CONF   = 0.7
MIN_TRACKING_CONF    = 0.5

# ── MediaPipe ────────────────────────────────────────────────
MP_MAX_HANDS         = 1
MP_DETECT_CONFIDENCE = 0.7
MP_TRACK_CONFIDENCE  = 0.5

# ── Emergency ────────────────────────────────────────────────
EMERGENCY_COUNT_THRESHOLD = 3    # Berapa kali gesture dalam window waktu
EMERGENCY_TIME_WINDOW_SEC = 5    # Window waktu (detik)

# ── Label Gesture ────────────────────────────────────────────
# Huruf statis (didukung rule-based + ML)
ABJAD_LABELS = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "I", "K", "L", "M", "N", "O", "P", "Q",
    "R", "S", "T", "U", "V", "W", "X", "Y"
    # J dan Z dikecualikan (gesture dinamis — butuh motion tracking)
]

# Kata dasar
KATA_LABELS = [
    "HALO", "MAAF", "TOLONG", "TERIMA KASIH", "TIDAK", "OKE",
    "CINTA", "SAKIT", "DOKTER", "OBAT", "ANTRIAN", "DARURAT",
    "PERMISI", "BANTUAN", "TUNGGU"
]

# Gesture khusus (kontrol kalimat)
SPECIAL_LABELS = ["SPASI", "HAPUS", "KIRIM"]

# Semua label untuk training ML
ALL_LABELS = ABJAD_LABELS + SPECIAL_LABELS
