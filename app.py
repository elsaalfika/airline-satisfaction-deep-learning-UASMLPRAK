#ini adalah file app.py

import pickle
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from pathlib import Path

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent

# --- MEMUAT ARTEFAK AI ASLI DARI GUI ---
try:
    print("\n>>> MEMULAI LOADING ARTEFAK AI...")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    encoders = joblib.load(BASE_DIR / "encoders.pkl")
    model_mlp = tf.keras.models.load_model(BASE_DIR / "best_mlp_model.keras")
    model_lstm = tf.keras.models.load_model(BASE_DIR / "best_lstm_model.keras")

    with open(BASE_DIR / "preprocessed_data.pkl", "rb") as f:
        FEATURE_COLUMNS = pickle.load(f)["feature_columns"]

    LABEL_TARGET = encoders["satisfaction"].classes_
    print("🎉 BERHASIL: Semua model dan scaler asli siap digunakan!")
except Exception as e:
    print(f"⚠️ GAGAL LOAD ARTEFAK: {e}")
    scaler = None
    encoders = {}
    model_mlp = None
    model_lstm = None
    FEATURE_COLUMNS = []
    LABEL_TARGET = ['neutral or dissatisfied', 'satisfied']

def preprocess_single_input(input_dict: dict, model_pilihan: str) -> np.ndarray:
    if scaler is None or not FEATURE_COLUMNS:
        raise RuntimeError("Artefak model belum termuat sempurna di server.")

    # Convert JSON input ke DataFrame Pandas
    df = pd.DataFrame([input_dict])

    # Label Encoding sesuai data training
    for kolom in ["Gender", "Customer Type", "Type of Travel"]:
        if kolom in encoders and kolom in df.columns:
            df[kolom] = encoders[kolom].transform(df[kolom])

    # One-Hot Encoding untuk Class
    df = pd.get_dummies(df, columns=["Class"], drop_first=True)

    # Selaraskan struktur kolom dengan masa training
    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    # Scaling nilai
    X = df.values.astype(np.float32)
    X_scaled = scaler.transform(X)

    # Reshape 3D jika arsitektur LSTM dipilih
    if model_pilihan == "LSTM":
        X_scaled = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

    return X_scaled

@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok", "message": "Backend berjalan pada Port 5001"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"status": "error", "message": "Payload JSON kosong"}), 400

    model_pilihan = data.get("model", "MLP")
    inputs = data.get("inputs", {})

    print(f"\n[REQUEST] Menerima data prediksi via Mobile menggunakan model: {model_pilihan}")

    try:
        if model_pilihan == "MLP" and model_mlp is None:
            return jsonify({"status": "error", "message": "Model MLP tidak tersedia"}), 500
        if model_pilihan == "LSTM" and model_lstm is None:
            return jsonify({"status": "error", "message": "Model LSTM tidak tersedia"}), 500

        # Eksekusi pipeline data asli
        X_final = preprocess_single_input(inputs, model_pilihan)
        model = model_mlp if model_pilihan == "MLP" else model_lstm
        
        # Prediksi Deep Learning nyata
        probabilitas = float(model.predict(X_final, verbose=0)[0][0])
        kelas_prediksi = 1 if probabilitas >= 0.5 else 0
        label_hasil = LABEL_TARGET[kelas_prediksi]

        print(f"[RESULT] Hasil Prediksi Server: {label_hasil} ({probabilitas*100:.2f}%)")

        return jsonify({
            "status": "success",
            "prediction": str(label_hasil),
            "probability": probabilitas
        })

    except Exception as e:
        print(f"❌ ERROR PREDIKSI: {str(e)}")
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    # DIUBAH KE PORT 5001 UNTUK MEMUTUSKAN KONEKSI DUMMY PORT 5000
    app.run(host="0.0.0.0", port=5001, debug=True)