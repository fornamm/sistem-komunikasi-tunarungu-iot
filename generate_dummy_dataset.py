"""
generate_dummy_dataset.py — Generator Dataset Sintetis (Development Only)
Sistem Komunikasi Tunarungu Berbasis Gesture (IoT) - PTA Skripsi

HANYA untuk menguji pipeline training/evaluasi saat pengembangan.
Dataset skripsi WAJIB direkam menggunakan collect_dataset.py dari tangan nyata.
"""

import csv
import random
import numpy as np

from config import DATASET_PATH, ALL_LABELS
from gesture_engine import normalize_landmarks


FIELD_NAMES = [f"{coord}{i}" for i in range(21) for coord in ["x", "y", "z"]] + ["label"]
SAMPLES_PER_LABEL = 50


class _Point:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = float(x), float(y), float(z)


def noise(val, magnitude=0.015):
    return val + random.uniform(-magnitude, magnitude)


def make_landmarks(base_y, thumb_extended, index_extended, middle_extended, ring_extended, pinky_extended):
    lm = [_Point(0.5, 0.5, 0.0) for _ in range(21)]

    wrist = _Point(0.5 + noise(0), base_y + noise(0), noise(0, 0.01))
    lm[0] = wrist

    thumb_base = _Point(wrist.x + 0.04, wrist.y - 0.02, noise(0, 0.01))
    thumb_pip = _Point(thumb_base.x + 0.03, thumb_base.y - (0.04 if thumb_extended else 0.01), noise(0, 0.01))
    thumb_dip = _Point(thumb_pip.x + 0.02, thumb_pip.y - (0.04 if thumb_extended else 0.01), noise(0, 0.01))
    thumb_tip = _Point(thumb_dip.x + 0.02, thumb_dip.y - (0.04 if thumb_extended else -0.02), noise(0, 0.01))
    lm[1], lm[2], lm[3], lm[4] = thumb_base, thumb_pip, thumb_dip, thumb_tip

    finger_data = [
        (5, 6, 7, 8, index_extended, 0.05),
        (9, 10, 11, 12, middle_extended, 0.00),
        (13, 14, 15, 16, ring_extended, -0.05),
        (17, 18, 19, 20, pinky_extended, -0.10),
    ]

    for base_idx, pip_idx, dip_idx, tip_idx, extended, x_offset in finger_data:
        base = _Point(wrist.x + x_offset + noise(0, 0.008), wrist.y - 0.04 + noise(0, 0.008), noise(0, 0.01))
        pip = _Point(base.x + noise(0, 0.008), base.y - 0.05 + noise(0, 0.008), noise(0, 0.01))
        dip = _Point(pip.x + noise(0, 0.008), pip.y - (0.03 if extended else -0.01) + noise(0, 0.008), noise(0, 0.01))
        tip = _Point(dip.x + noise(0, 0.008), dip.y - (0.04 if extended else -0.03) + noise(0, 0.008), noise(0, 0.01))
        lm[base_idx], lm[pip_idx], lm[dip_idx], lm[tip_idx] = base, pip, dip, tip

    return lm


def get_gesture_pattern(label):
    patterns = {
        "A":     (True,  False, False, False, False),
        "B":     (False, True,  True,  True,  True),
        "C":     (True,  False, True,  False, False),
        "D":     (False, True,  False, False, False),
        "E":     (False, False, False, False, False),
        "F":     (False, False, True,  True,  True),
        "G":     (True,  True,  False, True,  False),
        "H":     (False, True,  True,  False, False),
        "I":     (False, False, False, False, True),
        "K":     (True,  True,  True,  False, False),
        "L":     (True,  True,  False, False, False),
        "M":     (False, False, False, True,  False),
        "N":     (False, True,  False, True,  False),
        "O":     (True,  False, True,  True,  False),
        "P":     (True,  True,  True,  False, True),
        "Q":     (False, True,  False, True,  True),
        "R":     (True,  True,  False, False, True),
        "S":     (True,  False, False, False, True),
        "T":     (False, False, True,  True,  False),
        "U":     (False, True,  True,  False, True),
        "V":     (False, True,  True,  False, False),
        "W":     (False, True,  True,  True,  False),
        "X":     (False, False, True,  False, True),
        "Y":     (True,  False, False, False, True),
        "SPASI": (True,  True,  True,  True,  True),
        "HAPUS": (False, False, False, False, False),
        "KIRIM": (False, True,  False, False, True),
    }
    return patterns.get(label, (False, False, False, False, False))


def main():
    random.seed(42)
    with open(DATASET_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELD_NAMES)
        writer.writeheader()

        for label in ALL_LABELS:
            thumb_ext, idx_ext, mid_ext, ring_ext, pinky_ext = get_gesture_pattern(label)
            for _ in range(SAMPLES_PER_LABEL):
                base_y = random.uniform(0.35, 0.75)
                lm = make_landmarks(base_y, thumb_ext, idx_ext, mid_ext, ring_ext, pinky_ext)
                norm = normalize_landmarks(lm).reshape(21, 3)

                row = {}
                for i in range(21):
                    row[f"x{i}"] = round(float(norm[i, 0]), 6)
                    row[f"y{i}"] = round(float(norm[i, 1]), 6)
                    row[f"z{i}"] = round(float(norm[i, 2]), 6)
                row["label"] = label
                writer.writerow(row)

    print(f"[INFO] Dataset sintetis dibuat: {DATASET_PATH}")
    print(f"       Total: {len(ALL_LABELS) * SAMPLES_PER_LABEL} sampel ({len(ALL_LABELS)} label)")
    print("[WARN] Dataset ini HANYA untuk testing pipeline, bukan data penelitian.")


if __name__ == "__main__":
    main()
