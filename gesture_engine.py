"""
gesture_engine.py — Mesin Deteksi Gesture (tanpa GUI/MQTT)
Sistem Komunikasi Tunarungu Berbasis Gesture (IoT) - PTA Skripsi

Modul ini berisi SEMUA logika deteksi gesture:
  - normalize_landmarks()       : normalisasi koordinat relatif
  - detect_abjad_rules()        : rule-based A–Y (scale- & handedness-invariant)
  - detect_kata_rules()         : rule-based 15 kata dasar
  - detect_special_rules()      : SPASI / HAPUS / KIRIM
  - is_emergency_gesture()      : deteksi kepalan darurat
  - detect_gesture()            : pipeline lengkap (ML + rule-based)

Dipisah dari cam_sensor.py agar:
  1. Bisa di-import oleh test_rules.py tanpa membuka kamera/GUI
  2. Bisa dipakai ulang oleh collect_dataset.py
  3. Lebih mudah di-maintain dan diuji secara terisolasi
"""

import os
import numpy as np

from config import (
    MODEL_PATH, SCALER_PATH, ENCODER_PATH, CONFIDENCE_THRESHOLD,
    ABJAD_LABELS, KATA_LABELS, SPECIAL_LABELS,
)

# ============================================================
# 1. ML MODEL (opsional — aktif otomatis jika tersedia)
# ============================================================
_model  = None
_scaler = None
_le     = None
ML_AVAILABLE = False

try:
    import pickle
    _files_ok = all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, ENCODER_PATH])
    if _files_ok:
        with open(MODEL_PATH,   "rb") as f: _model  = pickle.load(f)
        with open(SCALER_PATH,  "rb") as f: _scaler = pickle.load(f)
        with open(ENCODER_PATH, "rb") as f: _le     = pickle.load(f)
        # Hanya aktif jika dilatih data nyata (bukan dummy sintetis)
        if getattr(_model, "trained_on_real_data", False):
            ML_AVAILABLE = True
        else:
            _model = _scaler = _le = None
except Exception:
    pass


_ABJAD_SET   = set(ABJAD_LABELS)
_KATA_SET    = set(KATA_LABELS)
_SPECIAL_SET = set(SPECIAL_LABELS)


# ============================================================
# 2. NORMALISASI KOORDINAT
# ============================================================
def normalize_landmarks(lm):
    """
    Normalisasi 21 landmark MediaPipe menjadi koordinat relatif
    yang tidak terpengaruh oleh posisi atau jarak tangan dari kamera.

    Args:
        lm: list/sequence dari objek landmark MediaPipe (atribut .x .y .z)

    Returns:
        numpy array shape (63,) — urutan x0,y0,z0, x1,y1,z1, ..., x20,y20,z20
        Semua nilai dalam rentang [-1, 1].
    """
    coords = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    # Translasi: wrist (titik 0) jadi origin
    coords -= coords[0].copy()
    # Normalisasi skala
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 1e-6:
        coords /= max_dist
    return coords.flatten()


def lm_from_normalized(flat):
    """
    Konversi array flat (63,) kembali ke list objek-like (.x .y .z)
    agar kompatibel dengan fungsi rule-based.
    """
    class _P:
        __slots__ = ("x", "y", "z")
        def __init__(self, x, y, z):
            self.x, self.y, self.z = float(x), float(y), float(z)

    pts = flat.reshape(21, 3)
    return [_P(pts[i, 0], pts[i, 1], pts[i, 2]) for i in range(21)]


# ============================================================
# 3. HELPER — STATE JARI (SCALE- & HANDEDNESS-INVARIANT)
# ============================================================
def _finger_states(lm):
    """
    Hitung state seluruh jari dan metrik jarak yang scale-invariant.
    Menghasilkan rasio yang identik baik pada koordinat MediaPipe mentah
    maupun koordinat hasil normalize_landmarks().
    """
    def dist(a, b):
        return ((lm[a].x - lm[b].x) ** 2 + (lm[a].y - lm[b].y) ** 2) ** 0.5

    # Skala tangan (radius 2D maksimum dari pergelangan tangan lm[0])
    scale = max((dist(0, i) for i in range(1, 21)), default=1.0)
    if scale < 1e-6:
        scale = 1.0

    def rdist(a, b):
        return dist(a, b) / scale

    def dx(a, b):
        return (lm[a].x - lm[b].x) / scale

    def dy(a, b):
        return (lm[a].y - lm[b].y) / scale

    # Arah telapak tangan (tangan kanan flip -> +1, tangan kiri flip -> -1)
    palm_dir = 1.0 if lm[5].x >= lm[9].x else -1.0

    t  = lm[8].y  < lm[6].y    # telunjuk lurus ke atas
    m  = lm[12].y < lm[10].y   # tengah lurus ke atas
    m2 = lm[16].y < lm[14].y   # manis lurus ke atas
    k  = lm[20].y < lm[18].y   # kelingking lurus ke atas

    jUp   = lm[4].y < lm[3].y  # ibu jari ke atas
    jDown = lm[4].y > lm[3].y  # ibu jari ke bawah

    # Ibu jari ke DALAM kepalan (handedness-invariant):
    # tip ibu jari berada di antara x MCP telunjuk (5) dan tengah (9)
    # serta di bawah DIP ibu jari (3).
    x_min_59 = min(lm[5].x, lm[9].x)
    x_max_59 = max(lm[5].x, lm[9].x)
    thumb_between_59 = x_min_59 < lm[4].x < x_max_59
    jInner = jDown and thumb_between_59

    return dict(
        t=t, m=m, m2=m2, k=k,
        jUp=jUp, jDown=jDown, jInner=jInner,
        thumb_between_59=thumb_between_59,
        palm_dir=palm_dir,
        scale=scale,
        r8=rdist(4, 8), r12=rdist(4, 12),
        r16=rdist(4, 16), r20=rdist(4, 20),
        rMid=rdist(4, 10),
        dist=dist, rdist=rdist, dx=dx, dy=dy,
    )


# ============================================================
# 4. RULE-BASED — ABJAD (A–Y, kecuali J & Z dinamis)
# ============================================================
def detect_abjad_rules(lm):
    """
    Deteksi huruf A–Y (kecuali J dan Z yang butuh motion tracking).
    Semua threshold berbasis rasio terhadap skala tangan sehingga
    konsisten untuk koordinat mentah maupun ternormalisasi.

    Returns:
        str: nama huruf (A–Y) atau "-" jika tidak terdeteksi
    """
    s = _finger_states(lm)
    t, m, m2, k       = s["t"], s["m"], s["m2"], s["k"]
    jUp, jDown        = s["jUp"], s["jDown"]
    jInner            = s["jInner"]
    thumb_between_59  = s["thumb_between_59"]
    palm_dir          = s["palm_dir"]
    r8, r12, r16, r20 = s["r8"], s["r12"], s["r16"], s["r20"]
    rMid              = s["rMid"]
    dx, dy            = s["dx"], s["dy"]

    # ── 1. Berbasis jarak ujung jari ke ibu jari (paling spesifik) ──
    if r8 < 0.24 and r12 < 0.24 and r16 < 0.24 and r20 < 0.24:
        return "O"
    if r8 < 0.24 and r12 < 0.24 and r16 < 0.24 and not k:
        return "M"
    if r8 < 0.24 and r12 < 0.24 and not m2 and not k:
        return "N"
    if r8 < 0.22 and m and m2 and k:
        return "F"

    # ── 2. Arah menunjuk horizontal (H & G) — sebelum P/Q/V/U/D/L ──
    # H: telunjuk + tengah lurus sejajar menyamping (horizontal)
    if (abs(dx(8, 5)) > 0.25 and abs(dx(12, 9)) > 0.25
            and abs(dy(8, 12)) < 0.15 and abs(dy(8, 5)) < 0.22
            and not m2 and not k):
        return "H"

    # G: telunjuk menunjuk menyamping sejajar ibu jari
    if (abs(dx(8, 5)) > 0.25 and abs(dy(8, 5)) < 0.22
            and abs(dy(4, 3)) < 0.15
            and not m and not m2 and not k):
        return "G"

    # ── 3. Arah menunjuk ke bawah (P & Q) ─────────────────────
    # P: telunjuk + tengah menunjuk jauh ke bawah, ibu jari di atas MCP telunjuk
    if (dy(8, 6) > 0.25 and dy(12, 10) > 0.25
            and dy(8, 6) > abs(dx(8, 5))
            and not m2 and not k and jUp
            and lm[4].y < lm[5].y):
        return "P"

    # Q: telunjuk menunjuk jauh ke bawah (dominan vertikal), ibu jari lipat ke bawah
    if (dy(8, 6) > 0.25 and dy(8, 6) > abs(dx(8, 5))
            and not m and not m2 and not k and jDown):
        return "Q"

    # ── 4. Telunjuk + tengah lurus ke atas (K, R, U, V) ───────
    if t and m and not m2 and not k:
        # K: ibu jari menempel dekat pangkal/PIP jari tengah
        if rMid < 0.32:
            return "K"
        # R: telunjuk & tengah menyilang (tanda x ujung berlawanan dengan MCP)
        if (lm[8].x - lm[12].x) * palm_dir < 0:
            return "R"
        # U: telunjuk & tengah rapat
        if abs(dx(8, 12)) < 0.18:
            return "U"
        # V: telunjuk & tengah renggang
        return "V"

    # ── 5. Semua 4 jari utama terlipat (C, T, S, X, A, E) ────
    if not t and not m and not m2 and not k:
        # C: jari melengkung, ibu jari terbuka horizontal menjauh dari telapak
        if abs(dy(4, 3)) < 0.10 and (dx(4, 5) * palm_dir) > 0.25 and r8 > 0.35:
            return "C"

        # T: ibu jari lurus menyelip di antara MCP telunjuk & tengah
        if jUp and thumb_between_59:
            return "T"

        # S: kepalan dengan ibu jari melintang melewati MCP tengah (depan jari)
        if jUp and not jInner and ((lm[4].x - lm[9].x) * palm_dir <= 0):
            return "S"

        # X: telunjuk melengkung seperti kait, ibu jari posisi netral (bukan jUp/jDown)
        if lm[8].y > lm[7].y and not jUp and not jDown:
            return "X"

        # A: ibu jari lurus di samping telunjuk
        if jUp and not jInner:
            return "A"

        # E: ibu jari lipat biasa di luar kepalan (bukan jInner)
        if jDown and not jInner:
            return "E"

        return "-"

    # ── 6. Kombinasi jari lurus lainnya ───────────────────────
    # B: 4 jari lurus rapat, ibu jari lipat
    if t and m and m2 and k and jDown:
        return "B"

    # L: ibu jari + telunjuk lurus
    if jUp and t and not m and not m2 and not k:
        return "L"

    # D: hanya telunjuk lurus
    if not jUp and t and not m and not m2 and not k:
        return "D"

    # W: telunjuk + tengah + manis lurus
    if t and m and m2 and not k:
        return "W"

    # Y: ibu jari + kelingking lurus
    if jUp and k and not t and not m and not m2:
        return "Y"

    # I: hanya kelingking lurus
    if not jUp and not t and not m and not m2 and k:
        return "I"

    return "-"


# ============================================================
# 5. RULE-BASED — KATA DASAR (15 kata sesuai config.KATA_LABELS)
# ============================================================
def detect_kata_rules(lm):
    """
    Deteksi 15 kata dasar untuk fasilitas pelayanan publik.
    Seluruh kondisi saling lepas (mutually exclusive).

    Returns:
        str: nama kata atau "-"
    """
    s = _finger_states(lm)
    t, m, m2, k       = s["t"], s["m"], s["m2"], s["k"]
    jUp, jDown, jInner = s["jUp"], s["jDown"], s["jInner"]

    # Semua jari terlipat
    if not t and not m and not m2 and not k:
        if jInner:               return "DARURAT"
        if jUp:                  return "TERIMA KASIH"
        if jDown:                return "SAKIT"
        return "-"

    # 4 jari utama lurus
    if t and m and m2 and k:
        return "HALO" if jUp else "TOLONG"

    # 3 jari pertama lurus
    if t and m and m2 and not k:
        return "ANTRIAN" if jUp else "TUNGGU"

    # 3 jari terakhir lurus (pose OKE)
    if not t and m and m2 and k:
        return "OKE"

    # Kombinasi dengan kelingking
    if t and m and not m2 and k and jUp:        return "BANTUAN"
    if t and not m and not m2 and k and jUp:    return "CINTA"
    if not t and not m and not m2 and k:
        return "MAAF" if jUp else "OBAT"

    # Telunjuk + tengah lurus
    if t and m and not m2 and not k:            return "TIDAK"

    # Hanya telunjuk lurus
    if t and not m and not m2 and not k:
        return "PERMISI" if jUp else "DOKTER"

    return "-"


# ============================================================
# 6. RULE-BASED — KONTROL KALIMAT (0% bentrok dengan Abjad/Kata)
# ============================================================
def detect_special_rules(lm):
    """
    Deteksi gesture kontrol kalimat:
      - SPASI : 5 jari terbuka lurus (t, m, m2, k, jUp)
      - HAPUS : kepalan penuh dengan ibu jari ke dalam (jInner=True)
      - KIRIM : pose Metal/Rock (telunjuk + kelingking lurus, ibu jari lipat)
                -> tidak bentrok dengan huruf F maupun kata CINTA

    Returns:
        str: "SPASI" | "HAPUS" | "KIRIM" | "-"
    """
    s = _finger_states(lm)
    t, m, m2, k = s["t"], s["m"], s["m2"], s["k"]
    jUp, jInner = s["jUp"], s["jInner"]

    if t and m and m2 and k and jUp:                     return "SPASI"
    if not t and not m and not m2 and not k and jInner:  return "HAPUS"
    if not jUp and t and not m and not m2 and k:         return "KIRIM"
    return "-"


# ============================================================
# 7. DETEKSI EMERGENCY
# ============================================================
def is_emergency_gesture(lm):
    """
    Deteksi gesture darurat: kepalan penuh dengan ibu jari ke dalam (jInner=True).
    Berbeda secara fisik dari huruf E (jDown biasa, jInner=False).

    Returns:
        bool
    """
    s = _finger_states(lm)
    return (not s["t"] and not s["m"] and not s["m2"] and not s["k"]
            and s["jInner"])


# ============================================================
# 8. ML PREDICT
# ============================================================
def predict_ml(lm_normalized_flat):
    """
    Prediksi gesture via model ML.

    Args:
        lm_normalized_flat: numpy array (63,) dari normalize_landmarks()

    Returns:
        tuple: (gesture: str, confidence: float)
    """
    if _model is None or _scaler is None or _le is None:
        return "-", 0.0
    try:
        feat = _scaler.transform(lm_normalized_flat.reshape(1, -1))
        prob = _model.predict_proba(feat)[0]
        idx  = int(np.argmax(prob))
        return str(_le.inverse_transform([idx])[0]), float(prob[idx])
    except Exception:
        return "-", 0.0


def _is_label_valid_for_mode(label, mode):
    """Pastikan output ML sesuai dengan mode aktif."""
    if mode == "ABJAD":
        return label in _ABJAD_SET
    if mode == "KATA":
        return label in _KATA_SET
    if mode == "KALIMAT":
        return (label in _ABJAD_SET) or (label in _SPECIAL_SET) or (label in _KATA_SET)
    return False


# ============================================================
# 9. PIPELINE DETEKSI LENGKAP
# ============================================================
def detect_gesture(lm_raw, mode):
    """
    Pipeline deteksi gesture lengkap.

    Args:
        lm_raw : list 21 landmark MediaPipe asli (dengan .x .y .z)
        mode   : "ABJAD" | "KATA" | "KALIMAT"

    Returns:
        tuple: (gesture: str, confidence: float, source: "ml"|"rule")
    """
    norm_flat = normalize_landmarks(lm_raw)
    lm_norm   = lm_from_normalized(norm_flat)

    # ── ML (prioritas jika aktif, confidence cukup, & sesuai mode) ──
    if ML_AVAILABLE:
        gesture, conf = predict_ml(norm_flat)
        if conf >= CONFIDENCE_THRESHOLD and _is_label_valid_for_mode(gesture, mode):
            return gesture, conf, "ml"

    # ── Rule-based fallback ───────────────────────────────────
    if mode == "ABJAD":
        g = detect_abjad_rules(lm_norm)
        return (g, 1.0, "rule") if g != "-" else ("-", 0.0, "rule")

    elif mode == "KATA":
        g = detect_kata_rules(lm_norm)
        return (g, 1.0, "rule") if g != "-" else ("-", 0.0, "rule")

    elif mode == "KALIMAT":
        # Special dicek dulu — kini 0% bentrok dengan abjad A–Y (termasuk F & E)
        g = detect_special_rules(lm_norm)
        if g != "-":
            return g, 1.0, "rule"
        g = detect_abjad_rules(lm_norm)
        if g != "-":
            return g, 1.0, "rule"
        return "-", 0.0, "rule"

    return "-", 0.0, "rule"
