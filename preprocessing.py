"""
=====================================================================
 TAHAP 1 & 2: PREPROCESSING, TRANSFORMATION, DAN DATA SPLITTING
 Dataset : Airline Passenger Satisfaction (train.csv)
 Output  : preprocessed_data.pkl  -> berisi seluruh split data (numpy array)
           scaler.pkl              -> StandardScaler yang sudah di-fit
           encoders.pkl            -> LabelEncoder + daftar kolom final
 File ini bisa dijalankan langsung: python preprocessing.py
=====================================================================
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import joblib

# ---------------------------------------------------------------------------
# Konfigurasi path (sesuaikan jika lokasi file train.csv berbeda)
# ---------------------------------------------------------------------------
CSV_PATH = "train.csv"               # Lokasi dataset mentah
RANDOM_STATE = 42                    # Seed agar hasil split selalu konsisten


def load_data(csv_path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari file CSV."""
    df = pd.read_csv(csv_path)                       # Baca file CSV ke DataFrame
    print(f"[INFO] Data berhasil dimuat. Shape awal: {df.shape}")
    return df


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Membuang kolom index/ID yang tidak relevan untuk pemodelan."""
    kolom_dibuang = [c for c in ["Unnamed: 0", "id"] if c in df.columns]  # Cek kolom yang ada
    df = df.drop(columns=kolom_dibuang)                                  # Buang kolom tersebut
    print(f"[INFO] Kolom dibuang: {kolom_dibuang}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Menangani missing values dengan imputasi mean pada kolom numerik."""
    if "Arrival Delay in Minutes" in df.columns:
        rata2 = df["Arrival Delay in Minutes"].mean()             # Hitung rata-rata kolom
        jumlah_missing = df["Arrival Delay in Minutes"].isna().sum()
        df["Arrival Delay in Minutes"] = df["Arrival Delay in Minutes"].fillna(rata2)  # Isi NaN dengan mean
        print(f"[INFO] Imputasi mean pada 'Arrival Delay in Minutes': {jumlah_missing} nilai diisi dengan {rata2:.2f}")
    return df


def handle_outliers(df: pd.DataFrame, kolom_numerik: list) -> pd.DataFrame:
    """Penanganan outlier ringan menggunakan metode IQR capping (winsorizing)."""
    for kolom in kolom_numerik:
        Q1 = df[kolom].quantile(0.25)                  # Kuartil 1
        Q3 = df[kolom].quantile(0.75)                  # Kuartil 3
        IQR = Q3 - Q1                                   # Interquartile range
        batas_bawah = Q1 - 1.5 * IQR                    # Batas bawah outlier
        batas_atas = Q3 + 1.5 * IQR                     # Batas atas outlier
        jumlah_outlier = ((df[kolom] < batas_bawah) | (df[kolom] > batas_atas)).sum()
        df[kolom] = df[kolom].clip(lower=batas_bawah, upper=batas_atas)  # Cap nilai outlier (bukan dihapus)
        if jumlah_outlier > 0:
            print(f"[INFO] Outlier di-cap pada kolom '{kolom}': {jumlah_outlier} baris terpengaruh")
    return df


def encode_categorical_features(df: pd.DataFrame):
    """
    Encoding fitur kategorikal:
    - Gender, Customer Type, Type of Travel -> Label Encoding (biner, hanya 2 kategori)
    - Class -> One-Hot Encoding (3 kategori, agar tidak ada asumsi ordinal yang salah)
    - satisfaction (target) -> Label Encoding manual (1 = satisfied, 0 = neutral/dissatisfied)
    """
    encoders = {}  # Menyimpan semua encoder agar bisa dipakai ulang saat inference di GUI

    # --- Encoding kolom biner ---
    for kolom in ["Gender", "Customer Type", "Type of Travel"]:
        le = LabelEncoder()                              # Inisialisasi LabelEncoder baru
        df[kolom] = le.fit_transform(df[kolom])           # Fit dan transform kolom menjadi 0/1
        encoders[kolom] = le                              # Simpan encoder untuk dipakai lagi nanti
        print(f"[INFO] '{kolom}' di-encode -> {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # --- One-Hot Encoding untuk kolom Class (3 kategori) ---
    df = pd.get_dummies(df, columns=["Class"], drop_first=True)  # drop_first hindari multikolinearitas
    print(f"[INFO] 'Class' di-one-hot-encode menjadi kolom: {[c for c in df.columns if 'Class_' in c]}")

    # --- Encoding target/label ---
    le_target = LabelEncoder()
    df["satisfaction"] = le_target.fit_transform(df["satisfaction"])  # neutral/dissatisfied=0, satisfied=1
    encoders["satisfaction"] = le_target
    print(f"[INFO] Target 'satisfaction' di-encode -> {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")

    return df, encoders


def preprocess_and_split(csv_path: str = CSV_PATH):
    """
    Fungsi utama: menjalankan seluruh pipeline preprocessing lalu membagi
    dataset menjadi Training (80%), Validation (10%), dan Testing (10%).
    """
    # 1) Load data mentah
    df = load_data(csv_path)

    # 2) Buang kolom tidak perlu
    df = drop_unused_columns(df)

    # 3) Tangani missing value
    df = handle_missing_values(df)

    # 4) Tangani outlier ringan pada kolom numerik yang rawan ekstrem
    kolom_rawan_outlier = ["Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]
    df = handle_outliers(df, kolom_rawan_outlier)

    # 5) Encoding fitur kategorikal & target
    df, encoders = encode_categorical_features(df)

    # 6) Pisahkan fitur (X) dan target (y)
    X = df.drop(columns=["satisfaction"])     # Semua kolom kecuali target
    y = df["satisfaction"].values             # Target sebagai numpy array
    feature_columns = X.columns.tolist()      # Simpan urutan kolom -> WAJIB sama saat inference GUI
    X = X.values.astype(np.float32)           # Konversi ke numpy array float

    print(f"[INFO] Total fitur final setelah encoding: {len(feature_columns)} -> {feature_columns}")

    # 7) Scaling menggunakan StandardScaler (fit HANYA pada data training nanti, tapi
    #    di sini kita fit_transform seluruh X dulu untuk split, lalu refit di train)
    # --- Split 80% Train, 10% Validation, 10% Test ---
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )  # 80% train, 20% sisa (untuk val+test)

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
    )  # 20% dibagi rata -> 10% val, 10% test

    print(f"[INFO] Ukuran data -> Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # 8) Scaling: fit scaler HANYA pada data training agar tidak terjadi data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # Fit & transform data train
    X_val_scaled = scaler.transform(X_val)           # Transform saja (pakai parameter dari train)
    X_test_scaled = scaler.transform(X_test)         # Transform saja (pakai parameter dari train)

    # 9) Simpan seluruh artefak yang dibutuhkan tahap training & GUI
    data_dict = {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_columns": feature_columns,
    }

    with open("preprocessed_data.pkl", "wb") as f:
        pickle.dump(data_dict, f)                    # Simpan semua array hasil split

    joblib.dump(scaler, "scaler.pkl")                 # Simpan scaler untuk dipakai lagi di GUI
    joblib.dump(encoders, "encoders.pkl")             # Simpan encoder kategorikal untuk dipakai di GUI

    print("[SUKSES] preprocessed_data.pkl, scaler.pkl, dan encoders.pkl berhasil disimpan.")
    return data_dict, scaler, encoders


if __name__ == "__main__":
    preprocess_and_split(CSV_PATH)
