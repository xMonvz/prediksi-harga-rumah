# Proyek Akhir Machine Learning: Prediksi Harga Rumah (Regression)

Aplikasi web interaktif berbasis **Python & Streamlit** untuk memprediksi harga rumah menggunakan perbandingan algoritma **Linear Regression** dan **Random Forest Regressor**.

## Struktur File
- `app.py` : Aplikasi utama Streamlit (Preprocessing, EDA & Visualisasi, Modeling, Evaluasi, Interpretasi Hasil, dan Simulasi Prediksi).
- `dataset_harga_rumah.csv` : Dataset properti residensial berisi 1.520 record dan 9 fitur prediktor + 1 target (`harga_juta_rp`).
- `requirements.txt` : Daftar library Python yang dibutuhkan.

## Cara Menjalankan di Localhost
1. Buka terminal / Command Prompt di folder proyek ini.
2. Install library yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit di localhost:
   ```bash
   streamlit run app.py
   ```
4. Browser akan otomatis terbuka pada alamat `http://localhost:8501`.
