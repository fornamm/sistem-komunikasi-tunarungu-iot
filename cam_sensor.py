"""
cam_sensor.py — Aplikasi Utama Sisi Tunarungu
Sistem Komunikasi Tunarungu Berbasis Gesture (IoT) - PTA Skripsi

Semua logika deteksi gesture ada di gesture_engine.py.
File ini hanya berisi: GUI, kamera loop, MQTT, TTS, SQLite, mode switching.
"""

import cv2
import mediapipe as mp
import pyttsx3
import threading
import queue
import tkinter as tk
from PIL import Image, ImageTk
import sqlite3
import time
import os
import numpy as np

from config import (
    MQTT_BROKER, MQTT_PORT, MQTT_TOPIC_GESTURE,
    MQTT_TOPIC_KALIMAT, MQTT_TOPIC_EMERG,
    MQTT_KEEPALIVE, DWELL_TIME_MS, DB_PATH,
    EMERGENCY_COUNT_THRESHOLD, EMERGENCY_TIME_WINDOW_SEC,
    MP_MAX_HANDS, MP_DETECT_CONFIDENCE, MP_TRACK_CONFIDENCE,
)
from gesture_engine import (
    ML_AVAILABLE,
    detect_gesture,
    is_emergency_gesture,
)

print("[INIT] ML:", "AKTIF" if ML_AVAILABLE else "Rule-based only")

# ============================================================
# MQTT
# ============================================================
MQTT_ONLINE = False
mqtt_client = None
lbl_mqtt_status = None


def _refresh_mqtt_label():
    """Perbarui indikator status MQTT secara dinamis dari thread GUI."""
    if lbl_mqtt_status is None:
        return
    try:
        jendela.after(
            0,
            lambda: lbl_mqtt_status.config(
                text=("MQTT: Online" if MQTT_ONLINE else "MQTT: Offline"),
                fg=("#2ECC71" if MQTT_ONLINE else "#E74C3C"),
            ),
        )
    except Exception:
        pass

try:
    import paho.mqtt.client as _mqtt

    def _on_connect(cl, ud, fl, rc, props=None):
        global MQTT_ONLINE
        MQTT_ONLINE = (rc == 0)
        print("[MQTT]", "Connected" if rc == 0 else f"Failed rc={rc}")
        _refresh_mqtt_label()

    def _on_disconnect(cl, ud, rc, props=None):
        global MQTT_ONLINE
        MQTT_ONLINE = False
        _refresh_mqtt_label()

    mqtt_client = _mqtt.Client(_mqtt.CallbackAPIVersion.VERSION2)
    mqtt_client.on_connect    = _on_connect
    mqtt_client.on_disconnect = _on_disconnect
    mqtt_client.connect_async(MQTT_BROKER, MQTT_PORT, MQTT_KEEPALIVE)
    mqtt_client.loop_start()
    time.sleep(1.2)
except Exception as _e:
    print(f"[MQTT] Offline: {_e}")

def mqtt_publish(topic, msg):
    if mqtt_client and MQTT_ONLINE:
        try:
            mqtt_client.publish(topic, msg)
        except Exception:
            pass

# ============================================================
# SQLITE
# ============================================================
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_cur  = _conn.cursor()
_cur.executescript("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        gesture TEXT, mode TEXT, confidence REAL, source TEXT
    );
    CREATE TABLE IF NOT EXISTS kalimat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        kalimat TEXT, mode TEXT
    );
""")
_conn.commit()
_db_lock = threading.Lock()

def log_gesture(gesture, mode, confidence=1.0, source="rule"):
    with _db_lock:
        _cur.execute(
            "INSERT INTO history (gesture,mode,confidence,source) VALUES(?,?,?,?)",
            (gesture, mode, confidence, source))
        _conn.commit()

def log_kalimat(kalimat, mode):
    with _db_lock:
        _cur.execute(
            "INSERT INTO kalimat_history (kalimat,mode) VALUES(?,?)",
            (kalimat, mode))
        _conn.commit()

# ============================================================
# TTS
# ============================================================
_tts_q = queue.Queue()

def _tts_worker():
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)
    while True:
        txt = _tts_q.get()
        if txt == "__STOP__":
            break
        try:
            engine.say(txt)
            engine.runAndWait()
        except Exception:
            pass
        _tts_q.task_done()

threading.Thread(target=_tts_worker, daemon=True).start()

def bicara(txt):
    _tts_q.put(txt)

# ============================================================
# MEDIAPIPE & KAMERA
# ============================================================
mp_hands = mp.solutions.hands
_hands   = mp_hands.Hands(
    max_num_hands=MP_MAX_HANDS,
    min_detection_confidence=MP_DETECT_CONFIDENCE,
    min_tracking_confidence=MP_TRACK_CONFIDENCE,
)
mp_draw = mp.solutions.drawing_utils
cap     = cv2.VideoCapture(0)

# ============================================================
# STATE GLOBAL
# ============================================================
mode_aktif          = "ABJAD"
pesan_sebelumnya    = "-"
buffer_kalimat      = []
timer_dwell         = None
_is_committing      = False
emerg_timestamps    = []
_prev_emerg_active  = False
_last_emerg_sent    = 0.0
EMERGENCY_COOLDOWN_SEC = 3.0

# ============================================================
# SENTENCE BUILDER
# ============================================================
def reset_timer_dwell():
    global timer_dwell, _is_committing
    if timer_dwell:
        jendela.after_cancel(timer_dwell)
        timer_dwell = None
    _is_committing = False

def commit_to_buffer(gesture):
    global _is_committing
    if not _is_committing:
        return
    buffer_kalimat.append(gesture)
    label_kalimat.config(text="".join(buffer_kalimat))
    _is_committing = False

def handle_kirim():
    if not buffer_kalimat:
        return
    kal = "".join(buffer_kalimat)
    mqtt_publish(MQTT_TOPIC_KALIMAT, kal)
    bicara(kal)
    log_kalimat(kal, mode_aktif)
    buffer_kalimat.clear()
    label_kalimat.config(text="")
    label_deteksi.config(text="Deteksi:\n(Terkirim!)")
    jendela.after(1500, lambda: label_deteksi.config(text="Deteksi:\n-"))

def handle_spasi():
    buffer_kalimat.append(" ")
    label_kalimat.config(text="".join(buffer_kalimat))

def handle_hapus():
    if buffer_kalimat:
        buffer_kalimat.pop()
        label_kalimat.config(text="".join(buffer_kalimat))

def handle_reset():
    reset_timer_dwell()
    buffer_kalimat.clear()
    label_kalimat.config(text="")

# ============================================================
# MODE SWITCHING
# ============================================================
def set_mode(mode, color):
    global mode_aktif, pesan_sebelumnya
    mode_aktif = mode
    label_status_mode.config(text=f"MODE: {mode}", bg=color)
    pesan_sebelumnya = "-"
    if mode == "KALIMAT":
        handle_reset()

def keluar():
    reset_timer_dwell()
    _tts_q.put("__STOP__")
    if mqtt_client:
        try:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()
        except Exception:
            pass
    try:
        _hands.close()
    except Exception:
        pass
    cap.release()
    _conn.close()
    jendela.destroy()

# ============================================================
# GUI
# ============================================================
jendela = tk.Tk()
jendela.title("Sistem Komunikasi Tunarungu — IoT")
jendela.geometry("1150x640")
jendela.configure(bg="#2C3E50")
jendela.resizable(False, False)

tk.Label(jendela,
    text="Sistem Komunikasi Tunarungu Berbasis Gesture (IoT)",
    font=("Helvetica", 15, "bold"), bg="#2C3E50", fg="white"
).pack(pady=8)

frame_utama = tk.Frame(jendela, bg="#2C3E50")
frame_utama.pack()

# Kamera
label_video = tk.Label(frame_utama, bg="#000000", width=640, height=480)
label_video.pack(side=tk.LEFT, padx=10)

# Panel kontrol
frame_ctrl = tk.Frame(frame_utama, bg="#2C3E50")
frame_ctrl.pack(side=tk.LEFT, padx=15, fill=tk.Y)

label_status_mode = tk.Label(frame_ctrl,
    text="MODE: ABJAD", font=("Helvetica", 14, "bold"),
    bg="#E74C3C", fg="white", width=18, pady=6)
label_status_mode.pack(pady=8)

label_deteksi = tk.Label(frame_ctrl,
    text="Deteksi:\n-", font=("Helvetica", 20, "bold"),
    bg="#2C3E50", fg="#2ECC71")
label_deteksi.pack(pady=4)

# Status indicator
tk.Label(frame_ctrl,
    text=("ML: AKTIF" if ML_AVAILABLE else "ML: Rule-based"),
    font=("Helvetica", 9), bg="#2C3E50",
    fg="#2ECC71" if ML_AVAILABLE else "#E67E22"
).pack()

lbl_mqtt_status = tk.Label(frame_ctrl,
    text=("MQTT: Online" if MQTT_ONLINE else "MQTT: Offline"),
    font=("Helvetica", 9), bg="#2C3E50",
    fg="#2ECC71" if MQTT_ONLINE else "#E74C3C"
)
lbl_mqtt_status.pack(pady=(0,4))

# Sentence builder
frame_kal = tk.Frame(frame_ctrl, bg="#34495E", relief=tk.RIDGE, bd=2)
frame_kal.pack(pady=8, fill=tk.X, padx=4)

tk.Label(frame_kal, text="Penyusun Kalimat",
    font=("Helvetica", 11, "bold"), bg="#34495E", fg="#F1C40F"
).pack(pady=4)

label_kalimat = tk.Label(frame_kal, text="",
    font=("Helvetica", 15, "bold"), bg="#1A252F", fg="white",
    width=20, height=2, anchor="w", padx=6)
label_kalimat.pack(pady=4)

frame_btn_kal = tk.Frame(frame_kal, bg="#34495E")
frame_btn_kal.pack(pady=4)

for txt, cmd, col in [
    ("SPASI", handle_spasi,  "#F39C12"),
    ("←",    handle_hapus,  "#E67E22"),
    ("RESET", handle_reset,  "#C0392B"),
    ("KIRIM", handle_kirim,  "#27AE60"),
]:
    tk.Button(frame_btn_kal, text=txt, font=("Helvetica", 9),
        bg=col, fg="white" if txt in ("RESET","KIRIM") else "black",
        command=cmd, width=6).pack(side=tk.LEFT, padx=2)

tk.Label(frame_kal, text="(5 jari=SPASI | Kepalan dalam=HAPUS | Telunjuk+Kelingking=KIRIM)",
    font=("Helvetica", 7), bg="#34495E", fg="#BDC3C7").pack(pady=(0,4))

# Tombol mode
for txt, mode, color, fg in [
    ("Mode Abjad (A-Z)", "ABJAD",   "#E74C3C", "white"),
    ("Mode Kata Dasar",  "KATA",    "#3498DB", "white"),
    ("Mode Kalimat",     "KALIMAT", "#9B59B6", "white"),
]:
    tk.Button(frame_ctrl, text=txt, font=("Helvetica", 11),
        bg=color, fg=fg,
        command=lambda m=mode, c=color: set_mode(m, c),
        width=20).pack(pady=4)

tk.Label(frame_ctrl,
    text="Huruf: A-I, K-N, O-S, T-Y\n(J & Z: gesture dinamis, belum didukung)",
    font=("Helvetica", 8), bg="#2C3E50", fg="#7F8C8D").pack(pady=2)

tk.Button(frame_ctrl, text="Keluar",
    font=("Helvetica", 11), bg="#C0392B", fg="white",
    command=keluar, width=20).pack(side=tk.BOTTOM, pady=16)

# ============================================================
# MAIN LOOP KAMERA
# ============================================================
def update_kamera():
    global pesan_sebelumnya, timer_dwell, _is_committing
    global emerg_timestamps, _prev_emerg_active, _last_emerg_sent

    ok, img = cap.read()
    if not ok:
        jendela.after(15, update_kamera)
        return

    img    = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hasil  = _hands.process(imgRGB)

    pesan    = "-"
    conf     = 0.0
    src      = "rule"
    emerg_now = False

    if hasil.multi_hand_landmarks:
        for hlm in hasil.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hlm, mp_hands.HAND_CONNECTIONS)
            lm_raw = hlm.landmark

            # Emergency check (edge-triggered: 3x kepalan BARU dalam window waktu)
            if is_emergency_gesture(lm_raw):
                emerg_now = True
                now = time.time()
                if not _prev_emerg_active and (now - _last_emerg_sent >= EMERGENCY_COOLDOWN_SEC):
                    emerg_timestamps = [
                        ts for ts in emerg_timestamps
                        if now - ts <= EMERGENCY_TIME_WINDOW_SEC
                    ]
                    emerg_timestamps.append(now)
                    if len(emerg_timestamps) >= EMERGENCY_COUNT_THRESHOLD:
                        msg = "DARURAT! Saya butuh bantuan!"
                        mqtt_publish(MQTT_TOPIC_EMERG, msg)
                        bicara(msg)
                        log_gesture("EMERGENCY", mode_aktif, source="emergency")
                        emerg_timestamps.clear()
                        _last_emerg_sent = now
                        label_deteksi.config(text="Deteksi:\nDARURAT!")
                        jendela.after(2500, lambda: label_deteksi.config(
                            text="Deteksi:\n-"))

            pesan, conf, src = detect_gesture(lm_raw, mode_aktif)

    _prev_emerg_active = emerg_now

    # Overlay
    src_lbl = "ML" if src == "ml" else "Rule"
    cv2.putText(img, f"Mode: {mode_aktif}  [{src_lbl}]",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0), 2)
    if pesan != "-":
        cv2.putText(img, pesan,
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0,230,115), 3)

    # Handle gesture baru
    if pesan != "-" and pesan != pesan_sebelumnya:
        log_gesture(pesan, mode_aktif, conf, src)

        if mode_aktif in ("ABJAD", "KATA"):
            mqtt_publish(MQTT_TOPIC_GESTURE, pesan)
            bicara(pesan)
            label_deteksi.config(text=f"Deteksi:\n{pesan}")
            pesan_sebelumnya = pesan

        elif mode_aktif == "KALIMAT":
            reset_timer_dwell()
            if pesan == "SPASI":
                handle_spasi()
                label_deteksi.config(text="Deteksi:\n[SPASI]")
                pesan_sebelumnya = pesan
            elif pesan == "HAPUS":
                handle_hapus()
                label_deteksi.config(text="Deteksi:\n[HAPUS]")
                pesan_sebelumnya = pesan
            elif pesan == "KIRIM":
                handle_kirim()
                pesan_sebelumnya = pesan
            else:
                label_deteksi.config(text=f"Deteksi:\n{pesan}")
                pesan_sebelumnya = pesan
                _is_committing = True
                timer_dwell = jendela.after(
                    DWELL_TIME_MS,
                    lambda g=pesan: commit_to_buffer(g)
                )

    elif pesan == "-":
        reset_timer_dwell()
        pesan_sebelumnya = "-"

    # Tampilkan frame
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    img_tk  = ImageTk.PhotoImage(image=img_pil)
    label_video.imgtk = img_tk
    label_video.configure(image=img_tk)

    jendela.after(15, update_kamera)

# ── Entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    update_kamera()
    jendela.mainloop()
