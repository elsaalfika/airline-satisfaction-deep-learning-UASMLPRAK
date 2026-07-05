"""
=====================================================================
 TAHAP 1 (reshape khusus) & TAHAP 4: ARSITEKTUR & TRAINING MODEL 2 (LSTM)
 Input  : preprocessed_data.pkl (hasil dari preprocessing.py)
 Output : best_lstm_model.keras  -> model terbaik (checkpoint val_loss terendah)
          history_lstm.pkl       -> riwayat training untuk grafik
 Jalankan setelah preprocessing.py: python train_lstm.py
=====================================================================
"""

import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

EPOCHS = 50          # Sama dengan MLP agar perbandingan adil
BATCH_SIZE = 32       # Sama dengan MLP agar perbandingan adil


def load_preprocessed_data(path: str = "preprocessed_data.pkl"):
    """Memuat data hasil preprocessing yang sudah di-split & di-scale."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data


def reshape_for_lstm(X: np.ndarray) -> np.ndarray:
    """
    LSTM membutuhkan input 3D: [samples, time_steps, features].
    Karena dataset ini adalah data TABULAR (bukan sekuens asli),
    kita gunakan time_steps = 1, sehingga setiap baris data dianggap
    sebagai satu "urutan" tunggal yang berisi seluruh fitur.
    """
    return X.reshape((X.shape[0], 1, X.shape[1]))  # [samples, time_steps=1, features]


def build_lstm_model(time_steps: int, n_features: int) -> tf.keras.Model:
    """
    Membangun arsitektur LSTM untuk data tabular:
    - LSTM layer menangkap relasi antar-fitur dalam satu "urutan" (time_steps=1)
    - Dropout untuk mencegah overfitting
    - Dense layer tambahan sebelum output
    - Output layer Sigmoid untuk binary classification
    """
    model = models.Sequential(name="LSTM_Airline_Satisfaction")

    model.add(layers.Input(shape=(time_steps, n_features)))   # Input 3D: (time_steps, features)

    model.add(layers.LSTM(64, activation="tanh", return_sequences=False))  # Layer LSTM utama
    model.add(layers.Dropout(0.3))                              # Drop 30% neuron secara acak

    model.add(layers.Dense(32, activation="relu"))             # Dense layer tambahan
    model.add(layers.Dropout(0.2))

    model.add(layers.Dense(1, activation="sigmoid"))           # Output layer -> probabilitas kelas 1

    return model


def train_lstm():
    # 1) Muat data hasil preprocessing
    data = load_preprocessed_data()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    # 2) Reshape data menjadi 3D agar kompatibel dengan input layer LSTM
    X_train_lstm = reshape_for_lstm(X_train)
    X_val_lstm = reshape_for_lstm(X_val)
    X_test_lstm = reshape_for_lstm(X_test)

    time_steps = X_train_lstm.shape[1]      # = 1
    n_features = X_train_lstm.shape[2]      # jumlah fitur
    print(f"[INFO] Shape input LSTM -> time_steps: {time_steps}, features: {n_features}")

    # 3) Bangun arsitektur model
    model = build_lstm_model(time_steps, n_features)

    # 4) Compile model: Adam optimizer, binary_crossentropy, metrik akurasi (sama seperti MLP)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # 5) Callback: simpan model terbaik & early stopping (identik dengan setup MLP)
    checkpoint = callbacks.ModelCheckpoint(
        filepath="best_lstm_model.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1,
    )

    # 6) Training model
    history = model.fit(
        X_train_lstm, y_train,
        validation_data=(X_val_lstm, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stop],
        verbose=1,
    )

    # 7) Simpan riwayat training untuk grafik
    with open("history_lstm.pkl", "wb") as f:
        pickle.dump(history.history, f)

    # 8) Evaluasi cepat pada data test
    test_loss, test_acc = model.evaluate(X_test_lstm, y_test, verbose=0)
    print(f"[HASIL] LSTM -> Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

    print("[SUKSES] best_lstm_model.keras dan history_lstm.pkl berhasil disimpan.")
    return model, history


if __name__ == "__main__":
    train_lstm()
