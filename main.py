import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. DATA LOADING
# ==========================================
# Membaca dataset.
df = pd.read_csv('HARGA RUMAH JAKSEL.csv', sep=';')

print("=== Data Awal (5 Baris Pertama) ===")
print(df.head())
print("\nInformasi Tipe Data Awal:")
print(df.dtypes)

# ==========================================
# 2. PREPROCESSING
# ==========================================

# A. Pembersihan Format Harga
# Menghapus tanda titik (.) pada kolom HARGA dan mengubahnya menjadi integer
df['HARGA'] = df['HARGA'].astype(str).str.replace('.', '', regex=False)
df['HARGA'] = pd.to_numeric(df['HARGA'], errors='coerce')

# B. Transformasi Data Kategorikal (Encoding)
# Mengubah kolom GRS (Garasi): "ADA" -> 1, "TIDAK ADA" -> 0
df['GRS'] = df['GRS'].apply(lambda x: 1 if x == 'ADA' else 0)

# C. Seleksi Fitur
# Memilih variabel Independen (X) dan Dependen (y)
features = ['LT', 'LB', 'JKT', 'JKM', 'GRS']
X = df[features]
y = df['HARGA']

print("\n=== Data Setelah Preprocessing ===")
print(X.head())

data_clean = pd.concat([X, y], axis=1).dropna()
X = data_clean[features]
y = data_clean['HARGA']

# ==========================================
# 3. DATA SPLITTING
# ==========================================
# Membagi data menjadi 80% Training dan 20% Testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nJumlah Data Latih: {len(X_train)}")
print(f"Jumlah Data Uji: {len(X_test)}")

# ==========================================
# 4. MODELING (Multiple Linear Regression)
# ==========================================
model = LinearRegression()
model.fit(X_train, y_train)

# Menampilkan Koefisien Regresi
print("\n=== Hasil Model Regresi ===")
print(f"Intercept (Konstanta): {model.intercept_:,.2f}")
coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print(coefficients)

# ==========================================
# 5. EVALUATION
# ==========================================
# Melakukan prediksi pada data uji
y_pred = model.predict(X_test)

# Menghitung metrik evaluasi
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n=== Evaluasi Kinerja Model ===")
print(f"R-Squared (Akurasi): {r2:.4f} (Model menjelaskan {r2*100:.2f}% variasi harga)")
print(f"MAE (Mean Absolute Error): Rp {mae:,.0f}")
print(f"RMSE (Root Mean Squared Error): Rp {rmse:,.0f}")

# Visualisasi: Harga Aktual vs Prediksi
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2) 

plt.xlabel("Harga Aktual")
plt.ylabel("Harga Prediksi")
plt.title("Scatter Plot: Harga Aktual vs Prediksi")
plt.grid(True)
plt.show()

# ==========================================
# 6. PREDICTION (Uji Coba Data Baru)
# ==========================================
# Contoh kasus: Rumah dengan LT=120, LB=100, 3 Kamar, 2 Kamar Mandi, Ada Garasi
# PERBAIKAN: Mengisi data list dan nama columns
data_baru = pd.DataFrame([[120, 100, 3, 2, 1]], 
                         columns=['LT', 'LB', 'JKT', 'JKM', 'GRS'])

prediksi_harga = model.predict(data_baru)
print(f"\n=== Simulasi Prediksi ===")
print(f"Spesifikasi:\nLT=120m2\nLB=100m2\nJKT=3\nJKM=2\nGRS=ADA (1)")
print(f"Estimasi Harga: Rp {prediksi_harga[0]:,.0f}")
