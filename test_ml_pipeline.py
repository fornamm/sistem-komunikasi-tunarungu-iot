"""
test_ml_pipeline.py — Verifikasi Model ML Setelah Training
Sistem Komunikasi Tunarungu Berbasis Gesture (IoT) - PTA Skripsi

Jalankan setelah train_model.py selesai:
  python test_ml_pipeline.py
"""

import os
import pickle
import numpy as np

from config import MODEL_PATH, SCALER_PATH, ENCODER_PATH


def main():
    files = {
        "Model": MODEL_PATH,
        "Scaler": SCALER_PATH,
        "Encoder": ENCODER_PATH,
    }
    missing = False
    for name, path in files.items():
        ok = os.path.exists(path)
        size = os.path.getsize(path) if ok else 0
        status = "OK" if ok else "MISSING"
        print(f"  {name:8s} ({path}): {status} ({size} bytes)")
        if not ok:
            missing = True

    if missing:
        print("\n[ERROR] File model belum lengkap. Jalankan train_model.py dulu.")
        return 1

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f:
        le = pickle.load(f)

    real_flag = getattr(model, "trained_on_real_data", False)
    n_features = getattr(model, "n_features_in_", 63)
    print(f"\nModel   : {type(model).__name__} ({n_features} features)")
    print(f"Data    : {'NYATA (ML aktif)' if real_flag else 'DUMMY (ML nonaktif di runtime)'}")
    print(f"Scaler  : mean shape {scaler.mean_.shape}")
    print(f"Encoder : {len(le.classes_)} kelas -> {list(le.classes_)}")

    rng = np.random.default_rng(42)
    sample = rng.uniform(-1.0, 1.0, size=(1, n_features))
    scaled = scaler.transform(sample)
    probs = model.predict_proba(scaled)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    print(f"Test pred: {le.inverse_transform([idx])[0]} (confidence: {conf:.2%})")
    print("ML PIPELINE READY!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
