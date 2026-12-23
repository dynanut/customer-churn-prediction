# Sistem Prediksi Customer Churn (Telco)

Aplikasi web berbasis **Streamlit** untuk memprediksi potensi *customer churn* menggunakan model **Random Forest (Tuned)** hasil dari Tugas Besar Part 2.

- **Nama:** Alsya Hamdu Kusuma
- **NPM:** 202343501502
- **Dataset:** Telco Customer Churn (Kaggle)

## Struktur File
- `app.py` — Antarmuka pengguna (UI) Streamlit dan logika inferensi model.
- `model_churn.pth` — File model terlatih (`RandomForestClassifier` + `StandardScaler` + daftar kolom fitur).
- `requirements.txt` — Daftar *library* Python yang dibutuhkan.

## Cara Menjalankan di Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
