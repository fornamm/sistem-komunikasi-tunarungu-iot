"""
test_rules.py — Unit Test Rule-based Gesture Detection & Pipeline
Sistem Komunikasi Tunarungu Berbasis Gesture (IoT) - PTA Skripsi

Jalankan: python test_rules.py

Mengimpor langsung dari gesture_engine.py sehingga tidak perlu
membuka kamera, GUI, atau koneksi MQTT.
"""

import unittest
import sys
import numpy as np

from gesture_engine import (
    detect_abjad_rules,
    detect_kata_rules,
    detect_special_rules,
    detect_gesture,
    is_emergency_gesture,
    normalize_landmarks,
    lm_from_normalized,
)


# ── Stub landmark MediaPipe ────────────────────────────────────
class FakeLM:
    """Simulasi satu titik landmark MediaPipe."""
    def __init__(self, x=0.5, y=0.5, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)


def mirror_left_hand(lm):
    """Cerminkan landmark secara horizontal untuk simulasi tangan kiri."""
    return [FakeLM(1.0 - p.x, p.y, p.z) for p in lm]


def make_lm(wrist_y=0.8,
            thumb_up=False,
            index_up=False,
            middle_up=False,
            ring_up=False,
            pinky_up=False,
            thumb_inner=False):
    """
    Buat array 21 FakeLM untuk simulasi posisi tangan KANAN dari depan (flipped).

    Koordinat y (MediaPipe: y=0 atas, y=1 bawah):
      - Jari LURUS  (up=True):  tip.y < PIP.y
      - Jari LIPAT  (up=False): tip.y > PIP.y
    """
    lm = [FakeLM(0.50, wrist_y) for _ in range(21)]

    # Ibu jari (1-4)
    lm[1] = FakeLM(0.56, wrist_y - 0.01)
    lm[2] = FakeLM(0.59, wrist_y - 0.02)
    lm[3] = FakeLM(0.62, wrist_y - 0.04)

    if thumb_inner:
        lm[4] = FakeLM(0.52, lm[3].y + 0.03)
    elif thumb_up:
        lm[4] = FakeLM(0.64, lm[3].y - 0.08)
    else:
        lm[4] = FakeLM(0.65, lm[3].y + 0.03)

    # Telunjuk (5-8)
    pip_t = wrist_y - 0.09
    lm[5] = FakeLM(0.55, wrist_y - 0.04)
    lm[6] = FakeLM(0.55, pip_t)
    lm[7] = FakeLM(0.55, pip_t - 0.03)
    lm[8] = FakeLM(0.55, pip_t - 0.08 if index_up else pip_t + 0.03)

    # Tengah (9-12)
    pip_m = wrist_y - 0.09
    lm[9]  = FakeLM(0.50, wrist_y - 0.04)
    lm[10] = FakeLM(0.50, pip_m)
    lm[11] = FakeLM(0.50, pip_m - 0.03)
    lm[12] = FakeLM(0.50, pip_m - 0.08 if middle_up else pip_m + 0.03)

    # Manis (13-16)
    pip_r = wrist_y - 0.08
    lm[13] = FakeLM(0.45, wrist_y - 0.04)
    lm[14] = FakeLM(0.45, pip_r)
    lm[15] = FakeLM(0.45, pip_r - 0.03)
    lm[16] = FakeLM(0.45, pip_r - 0.08 if ring_up else pip_r + 0.03)

    # Kelingking (17-20)
    pip_k = wrist_y - 0.07
    lm[17] = FakeLM(0.40, wrist_y - 0.03)
    lm[18] = FakeLM(0.40, pip_k)
    lm[19] = FakeLM(0.40, pip_k - 0.03)
    lm[20] = FakeLM(0.40, pip_k - 0.08 if pinky_up else pip_k + 0.03)

    return lm


def make_abjad_pose(letter):
    """Helper pembuat pose sintetis untuk seluruh 24 huruf statis SIBI (A–Y)."""
    if letter == "A":
        return make_lm(thumb_up=True)
    if letter == "B":
        return make_lm(index_up=True, middle_up=True, ring_up=True, pinky_up=True)
    if letter == "C":
        lm = make_lm()
        lm[4] = FakeLM(0.65, lm[3].y)  # horizontal outward, wide gap to index
        return lm
    if letter == "D":
        return make_lm(index_up=True)
    if letter == "E":
        return make_lm()
    if letter == "F":
        lm = make_lm(middle_up=True, ring_up=True, pinky_up=True)
        lm[4] = FakeLM(0.55, lm[6].y + 0.01)
        lm[8] = FakeLM(0.56, lm[6].y + 0.02)
        return lm
    if letter == "G":
        lm = make_lm()
        lm[8] = FakeLM(lm[5].x + 0.12, lm[5].y)
        lm[4] = FakeLM(lm[3].x + 0.06, lm[3].y)
        return lm
    if letter == "H":
        lm = make_lm()
        lm[8]  = FakeLM(lm[5].x + 0.12, lm[5].y)
        lm[12] = FakeLM(lm[9].x + 0.12, lm[5].y)
        return lm
    if letter == "I":
        return make_lm(pinky_up=True)
    if letter == "K":
        lm = make_lm(thumb_up=True, index_up=True, middle_up=True)
        lm[4] = FakeLM(lm[10].x + 0.02, lm[10].y + 0.01)
        return lm
    if letter == "L":
        return make_lm(thumb_up=True, index_up=True)
    if letter == "M":
        lm = make_lm()
        lm[4]  = FakeLM(0.52, 0.72)
        lm[8]  = FakeLM(0.53, 0.73)
        lm[12] = FakeLM(0.51, 0.73)
        lm[16] = FakeLM(0.52, 0.74)
        lm[20] = FakeLM(0.40, 0.76)
        return lm
    if letter == "N":
        lm = make_lm()
        lm[4]  = FakeLM(0.52, 0.72)
        lm[8]  = FakeLM(0.53, 0.73)
        lm[12] = FakeLM(0.51, 0.73)
        lm[16] = FakeLM(0.42, 0.76)
        return lm
    if letter == "O":
        lm = make_lm()
        lm[4]  = FakeLM(0.50, 0.72)
        lm[8]  = FakeLM(0.51, 0.73)
        lm[12] = FakeLM(0.50, 0.73)
        lm[16] = FakeLM(0.49, 0.73)
        lm[20] = FakeLM(0.49, 0.74)
        return lm
    if letter == "P":
        lm = make_lm(thumb_up=True)
        lm[4]  = FakeLM(0.60, lm[5].y - 0.04)
        lm[8]  = FakeLM(0.55, lm[6].y + 0.08)
        lm[12] = FakeLM(0.50, lm[10].y + 0.08)
        return lm
    if letter == "Q":
        lm = make_lm()
        lm[8] = FakeLM(0.55, lm[6].y + 0.08)
        return lm
    if letter == "R":
        lm = make_lm(index_up=True, middle_up=True)
        lm[8]  = FakeLM(0.48, lm[6].y - 0.08)   # menyilang ke sisi jari tengah
        lm[12] = FakeLM(0.54, lm[10].y - 0.08)
        return lm
    if letter == "S":
        lm = make_lm(thumb_up=True)
        lm[4] = FakeLM(0.47, lm[3].y - 0.05)    # melintang depan kepalan melewati MCP tengah
        return lm
    if letter == "T":
        lm = make_lm(thumb_up=True)
        lm[4] = FakeLM(0.52, lm[3].y - 0.05)    # menyelip di antara MCP 5 (0.55) dan 9 (0.50)
        return lm
    if letter == "U":
        lm = make_lm(index_up=True, middle_up=True)
        lm[8]  = FakeLM(0.52, lm[6].y - 0.08)   # rapat dengan tengah (0.50)
        lm[12] = FakeLM(0.50, lm[10].y - 0.08)
        return lm
    if letter == "V":
        lm = make_lm(index_up=True, middle_up=True)
        lm[8]  = FakeLM(0.57, lm[6].y - 0.08)   # renggang
        lm[12] = FakeLM(0.48, lm[10].y - 0.08)
        return lm
    if letter == "W":
        return make_lm(index_up=True, middle_up=True, ring_up=True)
    if letter == "X":
        lm = make_lm()
        lm[4] = FakeLM(0.57, lm[3].y)           # ibu jari netral dekat pangkal
        lm[8] = FakeLM(0.55, lm[7].y + 0.06)    # ujung telunjuk menekuk di bawah DIP
        return lm
    if letter == "Y":
        return make_lm(thumb_up=True, pinky_up=True)
    raise ValueError(f"Unknown letter: {letter}")


# ============================================================
# TEST CASES
# ============================================================
class TestAll24Abjad(unittest.TestCase):
    """Uji seluruh 24 huruf statis SIBI (raw & melalui pipeline normalisasi)."""

    ALL_24 = [
        "A", "B", "C", "D", "E", "F", "G", "H",
        "I", "K", "L", "M", "N", "O", "P", "Q",
        "R", "S", "T", "U", "V", "W", "X", "Y",
    ]

    def test_semua_24_huruf_raw_dan_ternormalisasi(self):
        for letter in self.ALL_24:
            with self.subTest(huruf=letter):
                lm_raw = make_abjad_pose(letter)
                hasil_raw = detect_abjad_rules(lm_raw)
                hasil_pipe, conf, src = detect_gesture(lm_raw, "ABJAD")

                self.assertEqual(
                    hasil_raw, letter,
                    f"Raw detect_abjad_rules gagal untuk '{letter}', dapat: '{hasil_raw}'"
                )
                self.assertEqual(
                    hasil_pipe, letter,
                    f"Pipeline detect_gesture (normalized) gagal untuk '{letter}', dapat: '{hasil_pipe}'"
                )
                self.assertGreater(conf, 0.0)
                self.assertEqual(src, "rule")

    def test_tangan_kiri_mirror_untuk_pose_asimetris(self):
        """Pose sensitif arah (A, C, R, S, T, H, G) tetap akurat untuk tangan kiri."""
        for letter in ["A", "C", "R", "S", "T", "H", "G", "U", "V"]:
            with self.subTest(huruf_kiri=letter):
                lm_left = mirror_left_hand(make_abjad_pose(letter))
                hasil, _, _ = detect_gesture(lm_left, "ABJAD")
                self.assertEqual(
                    hasil, letter,
                    f"Tangan kiri gagal untuk '{letter}', dapat: '{hasil}'"
                )


class TestKataDasar(unittest.TestCase):
    """Uji seluruh 15 kata dasar sesuai config.KATA_LABELS."""

    def test_semua_15_kata(self):
        cases = {
            "HALO":         make_lm(thumb_up=True, index_up=True, middle_up=True, ring_up=True, pinky_up=True),
            "TOLONG":       make_lm(index_up=True, middle_up=True, ring_up=True, pinky_up=True),
            "ANTRIAN":      make_lm(thumb_up=True, index_up=True, middle_up=True, ring_up=True),
            "TUNGGU":       make_lm(index_up=True, middle_up=True, ring_up=True),
            "OKE":          make_lm(middle_up=True, ring_up=True, pinky_up=True),
            "BANTUAN":      make_lm(thumb_up=True, index_up=True, middle_up=True, pinky_up=True),
            "CINTA":        make_lm(thumb_up=True, index_up=True, pinky_up=True),
            "MAAF":         make_lm(thumb_up=True, pinky_up=True),
            "OBAT":         make_lm(pinky_up=True),
            "TIDAK":        make_lm(index_up=True, middle_up=True),
            "PERMISI":      make_lm(thumb_up=True, index_up=True),
            "DOKTER":       make_lm(index_up=True),
            "DARURAT":      make_lm(thumb_inner=True),
            "TERIMA KASIH": make_lm(thumb_up=True),
            "SAKIT":        make_lm(),
        }
        for kata, lm in cases.items():
            with self.subTest(kata=kata):
                hasil, _, _ = detect_gesture(lm, "KATA")
                self.assertEqual(hasil, kata)


class TestSpecialAndKalimat(unittest.TestCase):
    """Uji gestur kontrol kalimat & tidak ada bentrok dengan abjad."""

    def test_spasi(self):
        lm = make_lm(thumb_up=True, index_up=True, middle_up=True, ring_up=True, pinky_up=True)
        self.assertEqual(detect_special_rules(lm), "SPASI")
        hasil, _, _ = detect_gesture(lm, "KALIMAT")
        self.assertEqual(hasil, "SPASI")

    def test_hapus_kepalan_penuh(self):
        lm = make_lm(thumb_inner=True)
        self.assertEqual(detect_special_rules(lm), "HAPUS")
        hasil, _, _ = detect_gesture(lm, "KALIMAT")
        self.assertEqual(hasil, "HAPUS")

    def test_kirim_pose_metal(self):
        lm = make_lm(index_up=True, pinky_up=True)  # jempol lipat
        self.assertEqual(detect_special_rules(lm), "KIRIM")
        hasil, _, _ = detect_gesture(lm, "KALIMAT")
        self.assertEqual(hasil, "KIRIM")

    def test_huruf_F_tetap_bisa_diketik_di_mode_kalimat(self):
        """Bugfix: F tidak lagi tertelan oleh KIRIM di Mode KALIMAT."""
        lm_f = make_abjad_pose("F")
        self.assertEqual(detect_special_rules(lm_f), "-")
        hasil, _, _ = detect_gesture(lm_f, "KALIMAT")
        self.assertEqual(hasil, "F")


class TestBugfix(unittest.TestCase):
    """Verifikasi regresi bug-bug kritis yang telah diperbaiki."""

    def test_E_tidak_sama_dengan_HAPUS(self):
        lm_E = make_lm()
        lm_H = make_lm(thumb_inner=True)

        self.assertEqual(detect_abjad_rules(lm_E), "E")
        self.assertNotEqual(detect_special_rules(lm_E), "HAPUS")
        self.assertEqual(detect_special_rules(lm_H), "HAPUS")

    def test_emergency_tidak_sama_dengan_E(self):
        lm_E = make_lm()
        lm_kepalan = make_lm(thumb_inner=True)

        self.assertFalse(is_emergency_gesture(lm_E))
        self.assertTrue(is_emergency_gesture(lm_kepalan))
        self.assertTrue(is_emergency_gesture(mirror_left_hand(lm_kepalan)))

    def test_H_tidak_tertelan_V(self):
        """Bugfix: H harus terdeteksi sebagai H, bukan tertelan oleh V."""
        lm_H = make_abjad_pose("H")
        lm_V = make_abjad_pose("V")
        self.assertEqual(detect_gesture(lm_H, "ABJAD")[0], "H")
        self.assertEqual(detect_gesture(lm_V, "ABJAD")[0], "V")


class TestNormalisasi(unittest.TestCase):

    def test_output_shape(self):
        flat = normalize_landmarks(make_lm())
        self.assertEqual(flat.shape, (63,))

    def test_wrist_di_origin(self):
        flat = normalize_landmarks(make_lm())
        self.assertAlmostEqual(float(flat[0]), 0.0, places=5)
        self.assertAlmostEqual(float(flat[1]), 0.0, places=5)
        self.assertAlmostEqual(float(flat[2]), 0.0, places=5)

    def test_nilai_dalam_rentang(self):
        lm = make_lm(thumb_up=True, index_up=True, middle_up=True, ring_up=True, pinky_up=True)
        flat = normalize_landmarks(lm)
        self.assertLessEqual(float(np.max(np.abs(flat))), 1.0 + 1e-5)

    def test_posisi_invariant(self):
        lm_atas  = make_lm(wrist_y=0.3, thumb_up=True, index_up=True)
        lm_bawah = make_lm(wrist_y=0.8, thumb_up=True, index_up=True)
        diff = np.max(np.abs(normalize_landmarks(lm_atas) - normalize_landmarks(lm_bawah)))
        self.assertLess(float(diff), 1e-5)


if __name__ == "__main__":
    print("=" * 55)
    print("  Unit Test — Rule-based, Pipeline & Normalisasi")
    print("  Sistem Komunikasi Tunarungu (PTA Skripsi)")
    print("=" * 55 + "\n")
    unittest.main(verbosity=2)
