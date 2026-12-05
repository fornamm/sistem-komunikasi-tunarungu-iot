"""
petugas_app.py — Aplikasi Penerima Pesan (Sisi Petugas)
Sistem Komunikasi Tunarungu Berbasis Gesture (IoT) - PTA Skripsi

Fitur:
  - MQTT subscriber (gestur, kalimat, emergency)
  - Tampilan real-time pesan dari tunarungu
  - Alert darurat visual + bunyi
  - Riwayat pesan dengan timestamp
  - Tombol konfirmasi "Dipahami"
  - Auto-reconnect jika MQTT terputus
  - Logging ke SQLite lokal (petugas_history.db)

Jalankan bersamaan dengan cam_sensor.py di terminal berbeda:
  Terminal 1: python cam_sensor.py
  Terminal 2: python petugas_app.py
"""

import tkinter as tk
from tkinter import scrolledtext
import threading
import sqlite3
import time
import os
import queue
from datetime import datetime

# ── Import konfigurasi terpusat ────────────────────────────────
from config import (
    MQTT_BROKER, MQTT_PORT, MQTT_KEEPALIVE,
    MQTT_TOPIC_GESTURE, MQTT_TOPIC_KALIMAT, MQTT_TOPIC_EMERG,
    DB_PETUGAS,
)

# ── MQTT ───────────────────────────────────────────────────────
MQTT_AVAILABLE = False
try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    print("[WARN] paho-mqtt tidak ditemukan. Install: pip install paho-mqtt")

# ── Antrian pesan dari thread MQTT ke thread GUI ───────────────
_msg_queue = queue.Queue()

# ── SQLite log sisi petugas ────────────────────────────────────
_conn = sqlite3.connect(DB_PETUGAS, check_same_thread=False)
_cur  = _conn.cursor()
_cur.executescript("""
    CREATE TABLE IF NOT EXISTS pesan_masuk (
        id        INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        jenis     TEXT,      -- 'GESTURE', 'KALIMAT', 'EMERGENCY'
        isi       TEXT,
        confirmed INTEGER DEFAULT 0
    );
""")
_conn.commit()
_db_lock = threading.Lock()

def log_pesan(jenis, isi):
    with _db_lock:
        _cur.execute(
            "INSERT INTO pesan_masuk (jenis, isi) VALUES (?, ?)",
            (jenis, isi)
        )
        _conn.commit()
        return _cur.lastrowid

def konfirmasi_pesan(row_id):
    with _db_lock:
        _cur.execute(
            "UPDATE pesan_masuk SET confirmed=1 WHERE id=?", (row_id,)
        )
        _conn.commit()

# ── GUI ────────────────────────────────────────────────────────
class PetugasApp:

    WARNA = {
        "bg":          "#1A252F",
        "panel":       "#2C3E50",
        "panel_dark":  "#17202A",
        "accent":      "#2ECC71",
        "danger":      "#E74C3C",
        "warning":     "#F39C12",
        "info":        "#3498DB",
        "teks":        "#ECF0F1",
        "teks_redup":  "#7F8C8D",
        "kalimat_bg":  "#0D1117",
    }

    def __init__(self, root):
        self.root  = root
        self.mqtt  = None
        self.online = False
        self._last_row_id = None
        self._emergency_active = False

        root.title("Aplikasi Petugas — Sistem Komunikasi Tunarungu")
        root.geometry("820x680")
        root.configure(bg=self.WARNA["bg"])
        root.resizable(True, True)
        root.protocol("WM_DELETE_WINDOW", self._keluar)

        self._build_ui()
        self._setup_mqtt()
        self._poll_queue()

    # ── UI Builder ─────────────────────────────────────────────
    def _build_ui(self):
        W = self.WARNA

        # ── Header ──────────────────────────────────────────────
        frame_header = tk.Frame(self.root, bg=W["panel"], pady=10)
        frame_header.pack(fill=tk.X)

        tk.Label(
            frame_header,
            text="🖥️  Aplikasi Petugas — Penerima Pesan Tunarungu",
            font=("Helvetica", 14, "bold"),
            bg=W["panel"], fg=W["teks"]
        ).pack(side=tk.LEFT, padx=16)

        self.lbl_status = tk.Label(
            frame_header, text="⚪ Menghubungkan...",
            font=("Helvetica", 10), bg=W["panel"], fg=W["warning"]
        )
        self.lbl_status.pack(side=tk.RIGHT, padx=16)

        # ── Panel Darurat ────────────────────────────────────────
        self.frame_darurat = tk.Frame(
            self.root, bg=W["danger"], pady=0, height=0
        )
        self.frame_darurat.pack(fill=tk.X)
        self.frame_darurat.pack_propagate(False)

        self.lbl_darurat = tk.Label(
            self.frame_darurat,
            text="🚨  DARURAT! PENGGUNA MEMBUTUHKAN BANTUAN SEGERA! 🚨",
            font=("Helvetica", 14, "bold"),
            bg=W["danger"], fg="white"
        )
        self.lbl_darurat.pack(expand=True)

        tk.Button(
            self.frame_darurat,
            text="✅ Ditangani",
            font=("Helvetica", 10, "bold"),
            bg="#C0392B", fg="white",
            relief=tk.FLAT, padx=12, pady=3,
            command=self._dismiss_darurat
        ).pack(pady=(0,6))

        # ── Panel Pesan Terkini ──────────────────────────────────
        frame_terkini = tk.Frame(self.root, bg=W["panel"], pady=12)
        frame_terkini.pack(fill=tk.X, padx=12, pady=(10,0))

        tk.Label(
            frame_terkini, text="PESAN TERKINI",
            font=("Helvetica", 10, "bold"),
            bg=W["panel"], fg=W["teks_redup"]
        ).pack(anchor=tk.W, padx=10)

        # Gesture/kata terakhir
        self.lbl_gesture = tk.Label(
            frame_terkini, text="-",
            font=("Helvetica", 48, "bold"),
            bg=W["panel"], fg=W["accent"],
            height=2
        )
        self.lbl_gesture.pack(anchor=tk.W, padx=10)

        # Kalimat lengkap
        frame_kal = tk.Frame(frame_terkini, bg=W["kalimat_bg"],
                             relief=tk.RIDGE, bd=1)
        frame_kal.pack(fill=tk.X, padx=10, pady=(4,0))

        tk.Label(
            frame_kal, text="Kalimat:",
            font=("Helvetica", 9), bg=W["kalimat_bg"], fg=W["teks_redup"]
        ).pack(anchor=tk.W, padx=8, pady=(4,0))

        self.lbl_kalimat = tk.Label(
            frame_kal, text="(Belum ada kalimat)",
            font=("Helvetica", 16, "bold"),
            bg=W["kalimat_bg"], fg="white",
            anchor=tk.W, padx=8, pady=6, wraplength=760
        )
        self.lbl_kalimat.pack(fill=tk.X)

        # Tombol konfirmasi
        frame_btn = tk.Frame(frame_terkini, bg=W["panel"])
        frame_btn.pack(anchor=tk.E, padx=10, pady=6)

        tk.Button(
            frame_btn, text="✅  Dipahami",
            font=("Helvetica", 11, "bold"),
            bg=W["accent"], fg="white",
            relief=tk.FLAT, padx=16, pady=6,
            command=self._konfirmasi
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            frame_btn, text="🗑  Hapus",
            font=("Helvetica", 10),
            bg=W["panel_dark"], fg=W["teks_redup"],
            relief=tk.FLAT, padx=12, pady=6,
            command=self._hapus_terkini
        ).pack(side=tk.LEFT, padx=4)

        # ── Riwayat ──────────────────────────────────────────────
        frame_riwayat = tk.Frame(self.root, bg=W["bg"])
        frame_riwayat.pack(fill=tk.BOTH, expand=True,
                           padx=12, pady=(10,4))

        tk.Label(
            frame_riwayat, text="RIWAYAT PESAN",
            font=("Helvetica", 10, "bold"),
            bg=W["bg"], fg=W["teks_redup"]
        ).pack(anchor=tk.W)

        self.riwayat_box = scrolledtext.ScrolledText(
            frame_riwayat,
            font=("Consolas", 10),
            bg=W["panel_dark"], fg=W["teks"],
            insertbackground="white",
            state=tk.DISABLED,
            relief=tk.FLAT, bd=0,
            padx=8, pady=6
        )
        self.riwayat_box.pack(fill=tk.BOTH, expand=True)

        # Tag warna untuk riwayat
        self.riwayat_box.tag_config("darurat",  foreground="#E74C3C",
                                    font=("Consolas", 10, "bold"))
        self.riwayat_box.tag_config("kalimat",  foreground="#F1C40F")
        self.riwayat_box.tag_config("gesture",  foreground="#2ECC71")
        self.riwayat_box.tag_config("timestamp",foreground="#5D6D7E",
                                    font=("Consolas", 9))

        # ── Footer ────────────────────────────────────────────────
        frame_footer = tk.Frame(self.root, bg=W["panel_dark"], pady=4)
        frame_footer.pack(fill=tk.X, side=tk.BOTTOM)

        tk.Label(
            frame_footer,
            text=f"Subscribe: {MQTT_TOPIC_GESTURE}  |  {MQTT_BROKER}:{MQTT_PORT}",
            font=("Helvetica", 8),
            bg=W["panel_dark"], fg=W["teks_redup"]
        ).pack()

    # ── MQTT Setup ─────────────────────────────────────────────
    def _setup_mqtt(self):
        if not MQTT_AVAILABLE:
            self._update_status(False, "paho-mqtt tidak terinstall")
            return

        self.mqtt = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.mqtt.on_connect    = self._on_connect
        self.mqtt.on_disconnect = self._on_disconnect
        self.mqtt.on_message    = self._on_message

        def _connect_loop():
            while True:
                try:
                    self.mqtt.connect(MQTT_BROKER, MQTT_PORT, MQTT_KEEPALIVE)
                    self.mqtt.loop_forever()
                except Exception as e:
                    print(f"[MQTT] Gagal konek: {e} — coba ulang dalam 5 detik...")
                    self.online = False
                    _msg_queue.put(("__STATUS__", False, str(e)))
                    time.sleep(5)

        threading.Thread(target=_connect_loop, daemon=True).start()

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        if rc == 0:
            self.online = True
            client.subscribe([
                (MQTT_TOPIC_GESTURE, 0),
                (MQTT_TOPIC_KALIMAT, 0),
                (MQTT_TOPIC_EMERG,   0),
            ])
            _msg_queue.put(("__STATUS__", True, ""))
            print(f"[MQTT] Terhubung & subscribe ke semua topik.")
        else:
            _msg_queue.put(("__STATUS__", False, f"rc={rc}"))

    def _on_disconnect(self, client, userdata, rc, properties=None):
        self.online = False
        _msg_queue.put(("__STATUS__", False, "Terputus"))

    def _on_message(self, client, userdata, msg):
        topik = msg.topic
        isi   = msg.payload.decode("utf-8", errors="replace").strip()
        _msg_queue.put(("__MSG__", topik, isi))

    # ── Poll antrian dari GUI thread ────────────────────────────
    def _poll_queue(self):
        try:
            while not _msg_queue.empty():
                item = _msg_queue.get_nowait()
                if item[0] == "__STATUS__":
                    _, ok, err = item
                    self._update_status(ok, err)
                elif item[0] == "__MSG__":
                    _, topik, isi = item
                    self._handle_pesan(topik, isi)
        except Exception:
            pass
        self.root.after(100, self._poll_queue)

    # ── Handle pesan masuk ──────────────────────────────────────
    def _handle_pesan(self, topik, isi):
        ts      = datetime.now().strftime("%H:%M:%S")
        tanggal = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if topik == MQTT_TOPIC_EMERG:
            # ── DARURAT ────────────────────────────────────────
            self._last_row_id = log_pesan("EMERGENCY", isi)
            self._show_darurat(isi)
            self._tambah_riwayat(f"[{ts}] 🚨 DARURAT: {isi}\n",
                                 tag="darurat")

        elif topik == MQTT_TOPIC_KALIMAT:
            # ── KALIMAT LENGKAP ────────────────────────────────
            self._last_row_id = log_pesan("KALIMAT", isi)
            self.lbl_kalimat.config(text=isi, fg="#F1C40F")
            self.lbl_gesture.config(text="📨 Kalimat", fg="#F1C40F")
            self._tambah_riwayat(f"[{ts}] 📨 Kalimat : {isi}\n",
                                 tag="kalimat")
            # Flash background
            self._flash_panel()

        elif topik == MQTT_TOPIC_GESTURE:
            # ── GESTURE / KATA TUNGGAL ─────────────────────────
            self._last_row_id = log_pesan("GESTURE", isi)
            self.lbl_gesture.config(text=isi, fg=self.WARNA["accent"])
            self._tambah_riwayat(f"[{ts}] ✋ Gesture : {isi}\n",
                                 tag="gesture")

    def _show_darurat(self, pesan):
        """Tampilkan banner darurat."""
        self._emergency_active = True
        self.frame_darurat.config(height=80)
        self.frame_darurat.pack_propagate(True)
        # Flash warna
        self._flash_darurat(5)

    def _flash_darurat(self, n):
        if n <= 0 or not self._emergency_active:
            return
        current = self.frame_darurat.cget("bg")
        next_c  = "#C0392B" if current == self.WARNA["danger"] else self.WARNA["danger"]
        self.frame_darurat.config(bg=next_c)
        self.lbl_darurat.config(bg=next_c)
        self.root.after(400, lambda: self._flash_darurat(n-1))

    def _dismiss_darurat(self):
        self._emergency_active = False
        self.frame_darurat.config(height=0)
        self.frame_darurat.pack_propagate(False)

    def _flash_panel(self):
        """Kedipkan background sebentar saat kalimat masuk."""
        orig = self.WARNA["panel"]
        self.lbl_gesture.config(bg="#1A3A2A")
        self.root.after(300, lambda: self.lbl_gesture.config(bg=orig))

    # ── Aksi tombol ─────────────────────────────────────────────
    def _konfirmasi(self):
        if self._last_row_id:
            konfirmasi_pesan(self._last_row_id)
        ts = datetime.now().strftime("%H:%M:%S")
        self._tambah_riwayat(f"[{ts}] ✅ Petugas mengonfirmasi pesan.\n",
                             tag="timestamp")
        self.lbl_gesture.config(text="✅ Dipahami", fg=self.WARNA["accent"])
        self.root.after(2000, lambda: self.lbl_gesture.config(
            text="-", fg=self.WARNA["accent"]))

    def _hapus_terkini(self):
        self.lbl_gesture.config(text="-")
        self.lbl_kalimat.config(text="(Belum ada kalimat)", fg="white")

    # ── Status MQTT ─────────────────────────────────────────────
    def _update_status(self, online, err=""):
        if online:
            self.lbl_status.config(
                text=f"🟢 Online — {MQTT_BROKER}",
                fg=self.WARNA["accent"]
            )
        else:
            detail = f": {err}" if err else ""
            self.lbl_status.config(
                text=f"🔴 Offline{detail}",
                fg=self.WARNA["danger"]
            )

    # ── Riwayat ─────────────────────────────────────────────────
    def _tambah_riwayat(self, teks, tag="gesture"):
        self.riwayat_box.config(state=tk.NORMAL)
        self.riwayat_box.insert(tk.END, teks, tag)
        self.riwayat_box.see(tk.END)
        self.riwayat_box.config(state=tk.DISABLED)

    # ── Keluar ───────────────────────────────────────────────────
    def _keluar(self):
        if self.mqtt:
            try:
                self.mqtt.disconnect()
            except Exception:
                pass
        _conn.close()
        self.root.destroy()


# ── Entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Aplikasi Petugas — Sistem Komunikasi Tunarungu")
    print("=" * 55)
    print(f"  Broker  : {MQTT_BROKER}:{MQTT_PORT}")
    print(f"  Topik   : {MQTT_TOPIC_GESTURE}")
    print(f"            {MQTT_TOPIC_KALIMAT}")
    print(f"            {MQTT_TOPIC_EMERG}")
    print(f"  Log DB  : {DB_PETUGAS}")
    print("=" * 55 + "\n")

    root = tk.Tk()
    app  = PetugasApp(root)
    root.mainloop()
