"""
=====================================================================
 TAHAP 3: ARSITEKTUR & TRAINING MODEL 1 (MLP / Deep Neural Network)
 Input  : preprocessed_data.pkl (hasil dari preprocessing.py)
 Output : best_mlp_model.keras   -> model terbaik (checkpoint val_loss terendah)
          history_mlp.pkl        -> riwayat training untuk grafik
 Jalankan setelah preprocessing.py: python train_mlp.py
=====================================================================
"""

import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

# ---------------------------------------------------------------------------
# Konfigurasi agar hasil dapat direproduksi
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

EPOCHS = 50          # Jumlah epoch maksimum (sama dengan LSTM agar perbandingan adil)
BATCH_SIZE = 32       # Ukuran batch (sama dengan LSTM agar perbandingan adil)


def load_preprocessed_data(path: str = "preprocessed_data.pkl"):
    """Memuat data hasil preprocessing yang sudah di-split & di-scale."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data


def build_mlp_model(input_dim: int) -> tf.keras.Model:
    """
    Membangun arsitektur MLP (Multi-Layer Perceptron):
    - Dense layers bertingkat untuk menangkap pola non-linear pada data tabular
    - BatchNormalization untuk mempercepat & menstabilkan konvergensi
    - Dropout untuk mencegah overfitting
    - Output layer Sigmoid karena ini adalah binary classification
    """
    model = models.Sequential(name="MLP_Airline_Satisfaction")

    model.add(layers.Input(shape=(input_dim,)))            # Input layer sesuai jumlah fitur

    model.add(layers.Dense(128, activation="relu"))         # Hidden layer 1
    model.add(layers.BatchNormalization())                  # Normalisasi antar-batch
    model.add(layers.Dropout(0.3))                           # Drop 30% neuron secara acak

    model.add(layers.Dense(64, activation="relu"))          # Hidden layer 2
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.3))

    model.add(layers.Dense(32, activation="relu"))          # Hidden layer 3
    model.add(layers.Dropout(0.2))

    model.add(layers.Dense(1, activation="sigmoid"))        # Output layer -> probabilitas kelas 1 (satisfied)

    return model


def train_mlp():
    # 1) Muat data hasil preprocessing
    data = load_preprocessed_data()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    input_dim = X_train.shape[1]                            # Jumlah fitur input
    print(f"[INFO] Jumlah fitur input untuk MLP: {input_dim}")

    # 2) Bangun arsitektur model
    model = build_mlp_model(input_dim)

    # 3) Compile model: Adam optimizer, binary_crossentropy, metrik akurasi
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()                                          # Tampilkan ringkasan arsitektur

    # 4) Callback: simpan model terbaik berdasarkan val_loss terendah
    checkpoint = callbacks.ModelCheckpoint(
        filepath="best_mlp_model.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )
    # 5) Callback: hentikan training lebih awal jika tidak ada perbaikan (mencegah overfitting & hemat waktu)
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1,
    )

    # 6) Training model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stop],
        verbose=1,
    )

    # 7) Simpan riwayat training (untuk grafik akurasi/loss nanti)
    with open("history_mlp.pkl", "wb") as f:
        pickle.dump(history.history, f)

    # 8) Evaluasi cepat pada data test (evaluasi lengkap ada di evaluate_compare.py)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"[HASIL] MLP -> Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

    print("[SUKSES] best_mlp_model.keras dan history_mlp.pkl berhasil disimpan.")
    return model, history


if __name__ == "__main__":
    train_mlp()
