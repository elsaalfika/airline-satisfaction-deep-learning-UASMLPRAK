"""
#nama file ini adalah evaluate compare py
=====================================================================
 TAHAP 5: EVALUASI, GRAFIK, DAN KOMPARASI METRIK (MLP vs LSTM)
 Input  : preprocessed_data.pkl, history_mlp.pkl, history_lstm.pkl,
          best_mlp_model.keras, best_lstm_model.keras
 Output : grafik akurasi/loss, confusion matrix heatmap, tabel komparasi
 Jalankan setelah train_mlp.py dan train_lstm.py: python evaluate_compare.py
=====================================================================
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def load_all_artifacts():
    """Memuat seluruh data, model, dan riwayat training yang diperlukan."""
    with open("preprocessed_data.pkl", "rb") as f:
        data = pickle.load(f)

    with open("history_mlp.pkl", "rb") as f:
        history_mlp = pickle.load(f)

    with open("history_lstm.pkl", "rb") as f:
        history_lstm = pickle.load(f)

    model_mlp = tf.keras.models.load_model("best_mlp_model.keras")    # Load model MLP terbaik
    model_lstm = tf.keras.models.load_model("best_lstm_model.keras")  # Load model LSTM terbaik

    return data, history_mlp, history_lstm, model_mlp, model_lstm


def plot_training_curves(history_mlp, history_lstm):
    """
    Menampilkan grafik 'Model Accuracy' dan 'Model Loss' (Train vs Validation)
    untuk MLP dan LSTM secara berdampingan (subplots).
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))   # Grid 2x2: baris=metrik, kolom=model

    # --- Grafik Accuracy MLP ---
    axes[0, 0].plot(history_mlp["accuracy"], label="Train Accuracy")
    axes[0, 0].plot(history_mlp["val_accuracy"], label="Validation Accuracy")
    axes[0, 0].set_title("MLP - Model Accuracy")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # --- Grafik Accuracy LSTM ---
    axes[0, 1].plot(history_lstm["accuracy"], label="Train Accuracy")
    axes[0, 1].plot(history_lstm["val_accuracy"], label="Validation Accuracy")
    axes[0, 1].set_title("LSTM - Model Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # --- Grafik Loss MLP ---
    axes[1, 0].plot(history_mlp["loss"], label="Train Loss")
    axes[1, 0].plot(history_mlp["val_loss"], label="Validation Loss")
    axes[1, 0].set_title("MLP - Model Loss")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # --- Grafik Loss LSTM ---
    axes[1, 1].plot(history_lstm["loss"], label="Train Loss")
    axes[1, 1].plot(history_lstm["val_loss"], label="Validation Loss")
    axes[1, 1].set_title("LSTM - Model Loss")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Loss")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves_comparison.png", dpi=150)  # Simpan gambar untuk laporan
    plt.show()
    print("[INFO] Grafik training disimpan ke 'training_curves_comparison.png'")


def evaluate_model(model, X_test, y_test, nama_model: str):
    """Melakukan prediksi pada data testing dan menghitung metrik evaluasi."""
    y_prob = model.predict(X_test, verbose=0)               # Probabilitas hasil prediksi
    y_pred = (y_prob >= 0.5).astype(int).flatten()           # Threshold 0.5 -> kelas biner

    akurasi = accuracy_score(y_test, y_pred)
    presisi = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n[HASIL EVALUASI - {nama_model}]")
    print(f"Akurasi  : {akurasi:.4f}")
    print(f"Presisi  : {presisi:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

    return {
        "Model": nama_model,
        "Akurasi": akurasi,
        "Presisi": presisi,
        "Recall": recall,
        "F1-Score": f1,
        "Confusion Matrix": cm,
    }


def plot_confusion_matrices(cm_mlp, cm_lstm):
    """Menampilkan Confusion Matrix MLP dan LSTM berdampingan menggunakan Seaborn heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    label_kelas = ["Neutral/Dissatisfied", "Satisfied"]

    sns.heatmap(
        cm_mlp, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_kelas, yticklabels=label_kelas, ax=axes[0]
    )
    axes[0].set_title("Confusion Matrix - MLP")
    axes[0].set_xlabel("Prediksi")
    axes[0].set_ylabel("Aktual")

    sns.heatmap(
        cm_lstm, annot=True, fmt="d", cmap="Greens",
        xticklabels=label_kelas, yticklabels=label_kelas, ax=axes[1]
    )
    axes[1].set_title("Confusion Matrix - LSTM")
    axes[1].set_xlabel("Prediksi")
    axes[1].set_ylabel("Aktual")

    plt.tight_layout()
    plt.savefig("confusion_matrix_comparison.png", dpi=150)
    plt.show()
    print("[INFO] Confusion matrix disimpan ke 'confusion_matrix_comparison.png'")


def build_comparison_table(hasil_mlp: dict, hasil_lstm: dict) -> pd.DataFrame:
    """Menyusun tabel komparasi akhir antara MLP dan LSTM."""
    tabel = pd.DataFrame([
        {
            "Model": hasil_mlp["Model"],
            "Akurasi": hasil_mlp["Akurasi"],
            "Presisi": hasil_mlp["Presisi"],
            "Recall": hasil_mlp["Recall"],
            "F1-Score": hasil_mlp["F1-Score"],
        },
        {
            "Model": hasil_lstm["Model"],
            "Akurasi": hasil_lstm["Akurasi"],
            "Presisi": hasil_lstm["Presisi"],
            "Recall": hasil_lstm["Recall"],
            "F1-Score": hasil_lstm["F1-Score"],
        },
    ])
    return tabel


def main():
    # 1) Muat semua artefak yang diperlukan
    data, history_mlp, history_lstm, model_mlp, model_lstm = load_all_artifacts()
    X_test, y_test = data["X_test"], data["y_test"]

    # 2) Plot grafik akurasi & loss (train vs validation) untuk kedua model
    plot_training_curves(history_mlp, history_lstm)

    # 3) Evaluasi MLP pada data test (bentuk 2D, tidak perlu reshape)
    hasil_mlp = evaluate_model(model_mlp, X_test, y_test, "MLP")

    # 4) Evaluasi LSTM pada data test (perlu reshape ke 3D, sesuai saat training)
    X_test_lstm = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))
    hasil_lstm = evaluate_model(model_lstm, X_test_lstm, y_test, "LSTM")

    # 5) Tampilkan confusion matrix berdampingan
    plot_confusion_matrices(hasil_mlp["Confusion Matrix"], hasil_lstm["Confusion Matrix"])

    # 6) Tampilkan tabel komparasi akhir
    tabel_komparasi = build_comparison_table(hasil_mlp, hasil_lstm)
    print("\n=========== TABEL KOMPARASI AKHIR: MLP vs LSTM ===========")
    print(tabel_komparasi.to_string(index=False))
    tabel_komparasi.to_csv("comparison_table.csv", index=False)  # Simpan untuk dilampirkan di laporan
    print("\n[INFO] Tabel komparasi disimpan ke 'comparison_table.csv'")


if __name__ == "__main__":
    main()
