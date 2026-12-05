"""
train_model.py — Training Model ML untuk Deteksi Gesture
Sistem Komunikasi Tunarungu Berbasis Gesture (IoT) - PTA Skripsi

Jalankan setelah collect_dataset.py selesai merekam data nyata.
Output: models/gesture_model.pkl, gesture_scaler.pkl, label_encoder.pkl

Fitur untuk Skripsi:
  - Perbandingan 3 model: MLP, Random Forest, SVM
  - Confusion matrix visual (disimpan ke results/)
  - Classification report lengkap
  - Cross-validation k-fold
  - Laporan evaluasi otomatis ke results/evaluation_report.txt
"""

import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score)
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (aman di semua OS)
import matplotlib.pyplot as plt
import seaborn as sns

from config import (DATASET_PATH, MODEL_PATH, SCALER_PATH, ENCODER_PATH,
                    RESULTS_DIR)

# ── Cek dataset ────────────────────────────────────────────────
if not os.path.exists(DATASET_PATH):
    print(f"[ERROR] Dataset tidak ditemukan: {DATASET_PATH}")
    print("         Jalankan collect_dataset.py terlebih dahulu.")
    exit(1)

data = pd.read_csv(DATASET_PATH)
print(f"Dataset: {len(data)} sampel, {data['label'].nunique()} kelas")
print(f"Kelas  : {sorted(data['label'].unique())}")
print(f"\nJumlah per kelas:")
print(data["label"].value_counts().to_string())

# Validasi minimum sampel
MIN_SAMPLES = 20
small = data["label"].value_counts()[data["label"].value_counts() < MIN_SAMPLES]
if not small.empty:
    print(f"\n[WARN] Label dengan sampel < {MIN_SAMPLES}: {dict(small)}")
    print("       Disarankan minimal 50+ sampel per label untuk akurasi baik.")

X = data.iloc[:, :-1].values
y = data["label"].values

# ── Label encoding ─────────────────────────────────────────────
le = LabelEncoder()
y_enc = le.fit_transform(y)
with open(ENCODER_PATH, "wb") as f:
    pickle.dump(le, f)
print(f"\nLabel encoder disimpan: {len(le.classes_)} kelas")

# ── Train/test split ───────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# ── Scaling ───────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)
print("Scaler disimpan.")

# ── Definisi model ─────────────────────────────────────────────
models = {
    "MLP (Neural Network)": MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=32,
        max_iter=300,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        verbose=False,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    ),
    "SVM (RBF)": SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        random_state=42,
    ),
}

# ── Training & Evaluasi semua model ────────────────────────────
print("\n" + "="*60)
print("  TRAINING & EVALUASI MODEL")
print("="*60)

hasil_eval   = {}
best_acc     = 0.0
best_name    = ""
best_model   = None

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for nama, mdl in models.items():
    print(f"\n[{nama}]")
    print("  Training...", end=" ", flush=True)
    mdl.fit(X_train_sc, y_train)
    print("selesai.")

    train_acc = mdl.score(X_train_sc, y_train)
    test_acc  = mdl.score(X_test_sc,  y_test)
    cv_scores = cross_val_score(mdl, X_train_sc, y_train,
                                cv=kf, scoring="accuracy", n_jobs=-1)

    print(f"  Train Accuracy : {train_acc*100:.2f}%")
    print(f"  Test  Accuracy : {test_acc*100:.2f}%")
    print(f"  CV (5-fold)    : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    y_pred   = mdl.predict(X_test_sc)
    y_pred_l = le.inverse_transform(y_pred)
    y_true_l = le.inverse_transform(y_test)

    hasil_eval[nama] = {
        "model":      mdl,
        "train_acc":  train_acc,
        "test_acc":   test_acc,
        "cv_mean":    cv_scores.mean(),
        "cv_std":     cv_scores.std(),
        "y_pred":     y_pred_l,
        "y_true":     y_true_l,
        "report":     classification_report(y_true_l, y_pred_l),
        "cm":         confusion_matrix(y_true_l, y_pred_l,
                                       labels=list(le.classes_)),
    }

    if test_acc > best_acc:
        best_acc   = test_acc
        best_name  = nama
        best_model = mdl

print(f"\n🏆 Model terbaik: {best_name} (Test Acc: {best_acc*100:.2f}%)")

# ── Simpan model terbaik ───────────────────────────────────────
# Tandai bahwa model dilatih data nyata (bukan sintetis)
best_model.trained_on_real_data = True

with open(MODEL_PATH, "wb") as f:
    pickle.dump(best_model, f)
print(f"Model terbaik disimpan: {MODEL_PATH}")

# ── Visualisasi Confusion Matrix (semua model) ─────────────────
print("\nMembuat confusion matrix...")
os.makedirs(RESULTS_DIR, exist_ok=True)
kelas = list(le.classes_)

for nama, res in hasil_eval.items():
    fig, ax = plt.subplots(figsize=(max(8, len(kelas)*0.7),
                                    max(6, len(kelas)*0.6)))
    sns.heatmap(res["cm"], annot=True, fmt="d", cmap="Blues",
                xticklabels=kelas, yticklabels=kelas, ax=ax)
    ax.set_title(f"Confusion Matrix — {nama}\nTest Acc: {res['test_acc']*100:.2f}%",
                 fontsize=13)
    ax.set_xlabel("Prediksi", fontsize=11)
    ax.set_ylabel("Aktual",   fontsize=11)
    plt.tight_layout()
    fname = nama.replace(" ","_").replace("(","").replace(")","").replace("/","") + "_cm.png"
    fpath = os.path.join(RESULTS_DIR, fname)
    plt.savefig(fpath, dpi=150)
    plt.close()
    print(f"  Disimpan: {fpath}")

# ── Grafik perbandingan akurasi ─────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
nama_list  = list(hasil_eval.keys())
train_accs = [hasil_eval[n]["train_acc"]*100 for n in nama_list]
test_accs  = [hasil_eval[n]["test_acc"]*100  for n in nama_list]
cv_means   = [hasil_eval[n]["cv_mean"]*100   for n in nama_list]
cv_stds    = [hasil_eval[n]["cv_std"]*100    for n in nama_list]

x = np.arange(len(nama_list))
w = 0.25
ax.bar(x - w, train_accs, w, label="Train",         color="#3498DB")
ax.bar(x,     test_accs,  w, label="Test",          color="#2ECC71")
ax.bar(x + w, cv_means,   w, label="CV 5-fold",     color="#E67E22",
       yerr=cv_stds, capsize=4)
ax.set_xticks(x)
ax.set_xticklabels(nama_list, fontsize=10)
ax.set_ylabel("Akurasi (%)")
ax.set_title("Perbandingan Akurasi Model")
ax.set_ylim(0, 110)
ax.legend()
ax.grid(axis="y", alpha=0.3)
for bar in ax.patches:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8)
plt.tight_layout()
acc_path = os.path.join(RESULTS_DIR, "accuracy_comparison.png")
plt.savefig(acc_path, dpi=150)
plt.close()
print(f"  Grafik akurasi: {acc_path}")

# ── Plot training history MLP ──────────────────────────────────
mlp_mdl = hasil_eval["MLP (Neural Network)"]["model"]
if hasattr(mlp_mdl, "loss_curve_"):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(mlp_mdl.loss_curve_, label="Training Loss",       color="#E74C3C")
    if hasattr(mlp_mdl, "validation_scores_"):
        ax2 = ax.twinx()
        ax2.plot(mlp_mdl.validation_scores_, label="Val Accuracy",
                 color="#2ECC71", linestyle="--")
        ax2.set_ylabel("Validation Accuracy")
        ax2.legend(loc="upper right")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("MLP Training History")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    hist_path = os.path.join(RESULTS_DIR, "training_history.png")
    plt.savefig(hist_path, dpi=150)
    plt.close()
    print(f"  Training history: {hist_path}")

# ── Laporan evaluasi teks ──────────────────────────────────────
report_path = os.path.join(RESULTS_DIR, "evaluation_report.txt")
with open(report_path, "w", encoding="utf-8") as rpt:
    rpt.write("=" * 65 + "\n")
    rpt.write("  LAPORAN EVALUASI MODEL — SISTEM KOMUNIKASI TUNARUNGU\n")
    rpt.write("=" * 65 + "\n\n")
    rpt.write(f"Dataset: {len(data)} sampel, {data['label'].nunique()} kelas\n")
    rpt.write(f"Split  : 80% train / 20% test\n")
    rpt.write(f"CV     : 5-fold stratified\n\n")

    rpt.write("RINGKASAN AKURASI\n" + "-"*40 + "\n")
    rpt.write(f"{'Model':<25} {'Train':>8} {'Test':>8} {'CV Mean':>10} {'CV Std':>8}\n")
    rpt.write("-"*65 + "\n")
    for nama, res in hasil_eval.items():
        rpt.write(
            f"{nama:<25} {res['train_acc']*100:>7.2f}% "
            f"{res['test_acc']*100:>7.2f}% "
            f"{res['cv_mean']*100:>9.2f}% "
            f"±{res['cv_std']*100:>6.2f}%\n"
        )
    rpt.write(f"\n🏆 Model terbaik: {best_name} (Test: {best_acc*100:.2f}%)\n\n")

    for nama, res in hasil_eval.items():
        rpt.write("=" * 65 + "\n")
        rpt.write(f"CLASSIFICATION REPORT — {nama}\n")
        rpt.write("=" * 65 + "\n")
        rpt.write(res["report"] + "\n")

print(f"  Laporan evaluasi: {report_path}")

# ── Ringkasan akhir ────────────────────────────────────────────
print("\n" + "="*60)
print("  TRAINING SELESAI")
print("="*60)
print(f"  Model     : {MODEL_PATH}")
print(f"  Scaler    : {SCALER_PATH}")
print(f"  Encoder   : {ENCODER_PATH}")
print(f"  Results   : {RESULTS_DIR}/")
print(f"\n  Akurasi model terbaik ({best_name}):")
print(f"    Test  : {best_acc*100:.2f}%")
print(f"    CV    : {hasil_eval[best_name]['cv_mean']*100:.2f}% "
      f"± {hasil_eval[best_name]['cv_std']*100:.2f}%")
print("\n  Sekarang jalankan: python cam_sensor.py")
print("  ML akan aktif otomatis ✅")
print("="*60)
