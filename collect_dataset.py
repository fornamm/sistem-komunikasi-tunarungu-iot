"""
collect_dataset.py — Tool Pengumpulan Dataset Gesture Nyata
Sistem Komunikasi Tunarungu Berbasis Gesture (IoT) - PTA Skripsi

Cara pakai:
  1. Jalankan: python collect_dataset.py
  2. Tekan huruf A-Z untuk memilih label
     Tekan [ untuk SPASI, ] untuk HAPUS, \\ untuk KIRIM
  3. Tahan gestur → program auto-record setiap 300ms (mode auto)
     Atau tekan SPACE untuk record manual satu frame
  4. Tekan ESC untuk selesai dan simpan

Tips untuk dataset berkualitas:
  - Rekam dari berbagai jarak kamera (dekat/jauh)
  - Rekam dari berbagai sudut tangan (sedikit miring kiri/kanan)
  - Target minimal 100 sampel per label
  - Pastikan tangan terdeteksi (skeleton muncul di layar) sebelum record
"""

import cv2
import mediapipe as mp
import csv
import os
import time
import numpy as np
from config import (
    DATASET_PATH, ALL_LABELS,
    MP_MAX_HANDS, MP_DETECT_CONFIDENCE, MP_TRACK_CONFIDENCE
)
from gesture_engine import normalize_landmarks

# ── Konfigurasi ────────────────────────────────────────────────
TARGET_PER_LABEL   = 100    # target sampel per label
AUTO_RECORD_DELAY  = 0.3    # detik antar rekaman otomatis (auto mode)

# ── MediaPipe ──────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    max_num_hands=MP_MAX_HANDS,
    min_detection_confidence=MP_DETECT_CONFIDENCE,
    min_tracking_confidence=MP_TRACK_CONFIDENCE,
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# ── CSV setup ──────────────────────────────────────────────────
FIELD_NAMES = [f"{c}{i}" for i in range(21) for c in ["x","y","z"]] + ["label"]

file_baru = not os.path.exists(DATASET_PATH)
f      = open(DATASET_PATH, "a", newline="")
writer = csv.DictWriter(f, fieldnames=FIELD_NAMES)
if file_baru:
    writer.writeheader()
    print(f"[INFO] Dataset baru dibuat: {DATASET_PATH}")
else:
    print(f"[INFO] Menambahkan ke dataset yang ada: {DATASET_PATH}")

# ── Hitung sampel yang sudah ada ────────────────────────────────
count_per_label = {}
if not file_baru:
    import pandas as pd
    try:
        df_existing = pd.read_csv(DATASET_PATH)
        count_per_label = df_existing["label"].value_counts().to_dict()
        print(f"[INFO] Sampel yang sudah ada: {dict(count_per_label)}")
    except Exception:
        pass

# ── State ──────────────────────────────────────────────────────
label_aktif      = ""
auto_mode        = False
last_auto_time   = 0.0
total_recorded   = 0

def get_label_from_key(key):
    if ord('a') <= key <= ord('z'):
        return chr(key).upper()
    if ord('A') <= key <= ord('Z'):
        return chr(key)
    if ord('0') <= key <= ord('9'):
        return chr(key)
    if key == 91:   return "SPASI"   # [
    if key == 93:   return "HAPUS"   # ]
    if key == 92:   return "KIRIM"   # \\
    return None

def record_frame(lm_raw, label):
    """Simpan satu frame landmark (ternormalisasi) ke CSV."""
    global total_recorded
    norm = normalize_landmarks(lm_raw)
    row  = {}
    pts  = norm.reshape(21, 3)
    for i in range(21):
        row[f"x{i}"] = round(float(pts[i,0]), 6)
        row[f"y{i}"] = round(float(pts[i,1]), 6)
        row[f"z{i}"] = round(float(pts[i,2]), 6)
    row["label"] = label
    writer.writerow(row)
    f.flush()
    count_per_label[label] = count_per_label.get(label, 0) + 1
    total_recorded += 1
    return count_per_label[label]

def draw_ui(img, lm_detected):
    h, w = img.shape[:2]

    # Background panel atas
    cv2.rectangle(img, (0,0), (w, 90), (30,30,30), -1)

    cnt   = count_per_label.get(label_aktif, 0) if label_aktif else 0
    pct   = min(cnt / TARGET_PER_LABEL, 1.0)
    mode  = "AUTO 🔴" if auto_mode else "MANUAL"
    lbl   = label_aktif if label_aktif else "?"

    # Label aktif & jumlah
    cv2.putText(img, f"Label: {lbl}   Rekaman: {cnt}/{TARGET_PER_LABEL}",
                (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,100), 2)

    # Progress bar
    bar_x, bar_y, bar_w, bar_h = 10, 40, w-20, 14
    cv2.rectangle(img, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (60,60,60), -1)
    cv2.rectangle(img, (bar_x, bar_y),
                  (bar_x+int(bar_w*pct), bar_y+bar_h), (0,200,80), -1)
    cv2.putText(img, f"{pct*100:.0f}%",
                (bar_x+bar_w+4, bar_y+12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (180,180,180), 1)

    # Panduan
    cv2.putText(img,
                f"SPACE=manual  TAB=auto({mode})  ESC=selesai  A-Z/[]\\=label",
                (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    # Status tangan
    status_color = (0,255,0) if lm_detected else (0,0,255)
    status_text  = "TANGAN OK" if lm_detected else "TANGAN TIDAK TERDETEKSI"
    cv2.putText(img, status_text,
                (w-220, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)

    # Total sesi ini
    cv2.putText(img, f"Total sesi: {total_recorded}",
                (w-180, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,255), 1)

# ── Summary per label ──────────────────────────────────────────
def print_summary():
    print("\n" + "="*50)
    print("  RINGKASAN DATASET")
    print("="*50)
    all_labels_sorted = sorted(ALL_LABELS)
    for lbl in all_labels_sorted:
        cnt = count_per_label.get(lbl, 0)
        bar = "█" * int(cnt/TARGET_PER_LABEL*20) + "░" * (20-int(cnt/TARGET_PER_LABEL*20))
        status = "✅" if cnt >= TARGET_PER_LABEL else "⚠️ "
        print(f"  {status} {lbl:8s}: [{bar}] {cnt:4d}/{TARGET_PER_LABEL}")
    total = sum(count_per_label.values())
    print(f"\n  Total sampel: {total}")
    print(f"  Disimpan ke:  {DATASET_PATH}")
    print("="*50)

# ── Main loop ──────────────────────────────────────────────────
print("\n=== DATASET COLLECTOR ===")
print(f"Target: {TARGET_PER_LABEL} sampel per label")
print("Tekan A-Z untuk pilih label, SPACE untuk record manual")
print("Tekan TAB untuk toggle AUTO record")
print("Tekan '[' → SPASI, ']' → HAPUS, '\\' → KIRIM")
print("Tekan ESC untuk selesai\n")

window_name = "Dataset Collector"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 800, 520)

while True:
    ok, img = cap.read()
    if not ok:
        continue

    img    = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hasil  = hands.process(imgRGB)

    lm_detected = False
    lm_raw      = None

    if hasil.multi_hand_landmarks:
        for hand_lm in hasil.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_lm, mp_hands.HAND_CONNECTIONS)
            lm_raw      = hand_lm.landmark
            lm_detected = True

    draw_ui(img, lm_detected)
    cv2.imshow(window_name, img)

    # Auto-record
    if auto_mode and lm_detected and label_aktif:
        now = time.time()
        if now - last_auto_time >= AUTO_RECORD_DELAY:
            cnt = record_frame(lm_raw, label_aktif)
            last_auto_time = now
            print(f"  [AUTO] {label_aktif}: {cnt}/{TARGET_PER_LABEL}", end="\r")
            if cnt >= TARGET_PER_LABEL:
                print(f"\n  ✅ {label_aktif} selesai! Pilih label berikutnya.")
                auto_mode = False

    key = cv2.waitKey(1) & 0xFF

    if key == 27:   # ESC
        break
    elif key == ord(' '):   # SPACE — manual record
        if label_aktif and lm_detected:
            cnt = record_frame(lm_raw, label_aktif)
            print(f"  [MANUAL] {label_aktif}: {cnt}/{TARGET_PER_LABEL}")
        elif not label_aktif:
            print("  ⚠️  Pilih label dulu! (tekan huruf A-Z)")
        else:
            print("  ⚠️  Tangan tidak terdeteksi!")
    elif key == 9:   # TAB = toggle auto
        auto_mode = not auto_mode
        print(f"  Auto mode: {'ON' if auto_mode else 'OFF'}")
    else:
        new_label = get_label_from_key(key)
        if new_label:
            label_aktif = new_label
            auto_mode   = False   # reset auto saat ganti label
            cnt = count_per_label.get(label_aktif, 0)
            print(f"\n  Label aktif: {label_aktif} "
                  f"(sudah: {cnt}/{TARGET_PER_LABEL})")

f.close()
cap.release()
cv2.destroyAllWindows()
print_summary()
