# Diabetes Risk Prediction using LightGBM, CatBoost, and SHAP (Explainable AI)

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-green.svg)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-yellow.svg)](https://catboost.ai/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP%200.54-red.svg)](https://shap.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

Sebuah proyek komprehensif Machine Learning dan Explainable Artificial Intelligence (XAI) untuk memprediksi risiko penyakit diabetes berbasis dataset rekam medis skala besar (100.000 sampel). Proyek ini berfokus secara eksklusif pada pemodelan, optimasi, dan perbandingan dua algoritma *gradient boosting* terdepan: **LightGBM** dan **CatBoost**, dievaluasi dengan metrik utama **F1-Score**, serta diinterpretasikan secara transparan menggunakan **SHAP (SHapley Additive exPlanations)**.

---

## 1. Ringkasan & Tujuan Proyek

1. **Pemrosesan Data Bebas Kebocoran (*Leakage-Free*)**: Seluruh imputasi dan transformasi fitur dipelajari (*fit*) secara ketat hanya pada subset *Training*.
2. **Penanganan Ketidakseimbangan Kelas (*Class Imbalance*)**: Menggunakan teknik *cost-sensitive weighting* (`scale_pos_weight` pada LightGBM dan `auto_class_weights='Balanced'` pada CatBoost).
3. **Optimasi Threshold Probabilitas**: Menentukan ambang batas keputusan optimal secara empiris pada *Validation Set* untuk memaksimalkan F1-Score.
4. **Evaluasi Objektif & Komparatif**: Membandingkan akurasi, presisi, recall, F1-Score, ROC-AUC, dan PR-AUC pada 20.000 data uji (*Test Set*).
5. **Explainable AI (XAI)**: Menggunakan SHAP TreeExplainer untuk mengurai pengaruh global (beeswarm & bar plot) serta prediksi individual (waterfall plot) terhadap peluang risiko diabetes (`diabetes=1`).
6. **Eksperimen Ablasi Klinis (Eksperimen B)**: Menganalisis pengaruh ketiadaan data laboratorium darah (`HbA1c_level` dan `blood_glucose_level`) terhadap daya prediktif model.
7. **Standar Penelitian Akademik**: Menghasilkan visualisasi beresolusi tinggi (300 DPI), serialisasi model siap pakai, laporan eksperimen otomatis dalam format Markdown, dan 6 Jupyter Notebooks interaktif.

---

## 2. Spesifikasi Dataset

- **File**: `dataset/diabetes 1.csv`
- **Total Baris**: 100.000
- **Total Kolom**: 9 (8 variabel prediktor + 1 target biner)
- **Target**: `diabetes` (0 = Tidak Diabetes [91,5%], 1 = Diabetes [8,5%])
- **Rasio Imbalance**: 10,76 : 1

### Kamus Data (*Data Dictionary*):
| No | Variabel | Tipe Data | Perlakuan Preprocessing | Keterangan Klinis |
|---|---|---|---|---|
| 1 | `gender` | Categorical | LightGBM: OHE / CatBoost: Native | Jenis kelamin pasien |
| 2 | `age` | Numerical | Median Imputation | Usia pasien (tahun) |
| 3 | `hypertension` | Binary | Binary (0 / 1) | Riwayat hipertensi |
| 4 | `heart_disease` | Binary | Binary (0 / 1) | Riwayat penyakit jantung |
| 5 | `smoking_history` | Categorical | LightGBM: OHE / CatBoost: Native | Riwayat merokok |
| 6 | `bmi` | Numerical | Median Imputation | Indeks Massa Tubuh (kg/m²) |
| 7 | `HbA1c_level` | Numerical | Median Imputation | Kadar Hemoglobin Terglikasi (%) |
| 8 | `blood_glucose_level` | Numerical | Median Imputation | Kadar Glukosa Darah (mg/dL) |
| 9 | `diabetes` | Binary (Target) | Target Variable | Status diagnosis diabetes (0/1) |

---

## 3. Struktur Proyek

```
PROJECT_DIABETES/
├── dataset/
│   └── diabetes 1.csv                       # Dataset mentah 100k baris
│
├── notebooks/                               # 6 Notebooks interaktif Google Colab / Jupyter
│   ├── 01_data_understanding.ipynb          # EDA & visualisasi distribusi
│   ├── 02_data_preprocessing.ipynb          # Pipeline pemrosesan data & splitting
│   ├── 03_lightgbm_training.ipynb           # Pelatihan LightGBM & threshold tuning
│   ├── 04_catboost_training.ipynb           # Pelatihan CatBoost & threshold tuning
│   ├── 05_model_evaluation.ipynb           # Evaluasi metrik & eksperimen ablasi
│   └── 06_shap_explainability.ipynb         # SHAP TreeExplainer & feature importance
│
├── src/                                     # Modul kode Python terstruktur
│   ├── data_loader.py                       # Pembaca data & visualisasi EDA
│   ├── preprocessing.py                     # Pipeline ColumnTransformer & splitting
│   ├── train_lightgbm.py                    # Pelatihan & optimasi LightGBM
│   ├── train_catboost.py                    # Pelatihan & optimasi CatBoost
│   ├── evaluation.py                        # Kalkulasi metrik & plotting evaluasi
│   └── shap_explainer.py                    # SHAP extraction & perbandingan cross-model
│
├── models/                                  # Artefak model & serialisasi
│   ├── lightgbm_diabetes.pkl                # Model terlatih LightGBM
│   ├── preprocessor_lightgbm.pkl            # Pipeline OneHotEncoder & Imputer LightGBM
│   ├── catboost_diabetes.cbm                # Model native CatBoost
│   ├── catboost_diabetes.pkl                # Model CatBoost serialisasi Joblib
│   ├── model_thresholds.pkl                 # Ambang batas keputusan optimal
│   ├── feature_names.json                   # Daftar nama fitur input
│   └── experiment_config.json               # Konfigurasi parameter eksperimen
│
├── results/                                 # Output eksperimen akademik
│   ├── metrics/                             # CSV perbandingan performa & ablasi
│   │   ├── model_comparison.csv             # Tabel metrik LightGBM vs CatBoost
│   │   ├── experiment_b_ablation_comparison.csv # Tabel perbandingan ablasi fitur
│   │   └── shap_importance_comparison.csv   # Tabel peringkat kepentingan fitur SHAP
│   ├── figures/                             # Visualisasi resolusi tinggi (300 DPI)
│   │   ├── 01_target_distribution.png
│   │   ├── 02_numerical_histograms.png
│   │   ├── 03_numerical_boxplots.png
│   │   ├── 04_categorical_countplots.png
│   │   ├── 05_correlation_heatmap.png
│   │   ├── 06_f1_score_comparison.png
│   │   ├── 07_overall_metrics_comparison.png
│   │   ├── 08_confusion_matrix_comparison.png
│   │   ├── 09_roc_curve_comparison.png
│   │   ├── 10_pr_curve_comparison.png
│   │   ├── 11_optimal_threshold_comparison.png
│   │   ├── 12_classification_report_heatmap.png
│   │   ├── 13_shap_summary_lightgbm.png
│   │   ├── 14_shap_importance_lightgbm.png
│   │   ├── 15_shap_waterfall_lightgbm.png
│   │   ├── 16_shap_summary_catboost.png
│   │   ├── 17_shap_importance_catboost.png
│   │   ├── 18_shap_waterfall_catboost.png
│   │   └── 17_shap_feature_importance_comparison.png
│   └── reports/                             # Laporan penelitian akademik otomatis
│       └── experiment_report.md
│
├── config/
│   └── config.py                            # Konfigurasi path & hiperparameter terpusat
│
├── main.py                                  # Script orkestrator end-to-end (Phase 1 s/d 14)
├── generate_notebooks.py                    # Script pembuat 6 Jupyter Notebooks
├── requirements.txt                         # Daftar dependensi library
└── README.md                                # Dokumentasi proyek lengkap
```

---

## 4. Instalasi dan Pengaturan Environment

Proyek ini kompatibel dengan **Linux, Windows, macOS, VS Code, JupyterLab, dan Google Colab**.

### Langkah 1: Clone atau Buka Folder Proyek
```bash
cd /root/perkuliahan/ML/PROJECT_DIABETES
```

### Langkah 2: Buat dan Aktifkan Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate       # Pada Linux/macOS
# .venv\Scripts\activate        # Pada Windows Command Prompt
```

### Langkah 3: Install Dependensi
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 5. Cara Menjalankan Proyek

### A. Menjalankan Pipeline Lengkap (End-to-End Execution)
Untuk menjalankan seluruh tahapan eksperimen (Phase 1 hingga Phase 14) secara otomatis dan menghasilkan seluruh output, jalankan perintah:

```bash
python main.py
```

Pipeline akan memproses data, melatih model, mengoptimasi threshold, mengevaluasi model pada data uji, menghitung nilai SHAP, menjalankan studi ablasi, menyimpan artefak model, dan menulis laporan `experiment_report.md`.

### B. Menjalankan via Jupyter Notebook
Buka salah satu dari 6 notebook di dalam folder `notebooks/`:
```bash
jupyter notebook notebooks/
```

---

## 6. Hasil Eksperimen Utama (Data Uji 20.000 Sampel)

Evaluasi dilakukan pada 20.000 data uji independen (20% dari total dataset) menggunakan threshold optimal yang diperoleh dari validation set:

| Metrik Evaluasi | LightGBM | CatBoost | Selisih (LGBM - CB) |
|---|---|---|---|
| **Accuracy** | 0.9714 | **0.9718** | -0.0004 |
| **Precision** | **0.9593** | 0.9580 | +0.0013 |
| **Recall** | 0.6929 | **0.6982** | -0.0053 |
| **F1-Score (Metrik Utama)** | 0.8046 | **0.8078** | **-0.0032** |
| **ROC-AUC** | 0.9768 | **0.9800** | -0.0032 |
| **PR-AUC (Average Precision)** | 0.8766 | **0.8883** | -0.0117 |

> **Catatan Analisis**: 
> - **CatBoost** unggul tipis pada metrik utama **F1-Score (0.8078 vs 0.8046)** serta ROC-AUC dan PR-AUC.
> - Selisih F1-Score sebesar 0.0032 menunjukkan kedua algoritma memiliki performa yang sangat kompetitif dan seimbang pada dataset tabular ini.
> - Kedua model mencapai presisi sangat tinggi (~95.9%), meminimalkan *false alarm* pada diagnosis risiko diabetes.

---

## 7. Temuan Explainable AI (XAI) dengan SHAP

Peringkat kontribusi variabel klinis terhadap risiko diabetes (`diabetes=1`) berdasarkan nilai rata-rata absolut SHAP (*Mean |SHAP|*):

| Peringkat | Variabel Klinis | LightGBM Mean \|SHAP\| | CatBoost Mean \|SHAP\| | Rata-rata Cross-Model |
|:---:|---|:---:|:---:|:---:|
| 1 | **HbA1c_level** | 3.0931 | 2.6917 | **2.8924** |
| 2 | **blood_glucose_level** | 2.2669 | 1.6880 | **1.9774** |
| 3 | **age** | 1.0687 | 0.7011 | **0.8849** |
| 4 | **bmi** | 0.5399 | 0.4438 | **0.4919** |
| 5 | **smoking_history** | 0.2688 | 0.1996 | **0.2342** |
| 6 | **gender** | 0.0934 | 0.1525 | **0.1230** |
| 7 | **hypertension** | 0.0650 | 0.1638 | **0.1144** |
| 8 | **heart_disease** | 0.0299 | 0.0841 | **0.0570** |

### Wawasan Klinis dari Plot SHAP:
- **Biokimia Darah**: `HbA1c_level` (2.8924) dan `blood_glucose_level` (1.9774) mendominasi kontribusi keputusan model (>78% dari total magnitudo pengaruh SHAP). Nilai tinggi pada kedua fitur ini secara konsisten mendorong log-odds prediksi ke arah positif (berisiko diabetes).
- **Faktor Demografis**: Usia lanjut (`age`, 0.8849) dan Indeks Massa Tubuh tinggi (`bmi`, 0.4919) menjadi faktor pendorong sekunder yang signifikan.
- **Riwayat & Kardiovaskular**: Riwayat merokok (`smoking_history`), jenis kelamin (`gender`), hipertensi (`hypertension`), dan riwayat penyakit jantung (`heart_disease`) memberikan kontribusi risiko tambahan.

---

## 8. Studi Ablasi Klinis (Eksperimen B)

Eksperimen komparatif untuk menguji performa model ketika parameter laboratorium darah invasif (`HbA1c_level` dan `blood_glucose_level`) ditiadakan:

| Metrik Evaluasi | LightGBM (Semua Fitur) | LightGBM (Tanpa Lab Darah) | CatBoost (Semua Fitur) | CatBoost (Tanpa Lab Darah) |
|---|:---:|:---:|:---:|:---:|
| **Accuracy** | **0.9714** | 0.8365 | **0.9718** | 0.8421 |
| **Precision** | **0.9593** | 0.2802 | **0.9580** | 0.2873 |
| **Recall** | **0.6929** | 0.5888 | **0.6982** | 0.5794 |
| **F1-Score** | **0.8046** | 0.3797 | **0.8078** | 0.3842 |
| **ROC-AUC** | **0.9768** | 0.8347 | **0.9800** | 0.8387 |
| **PR-AUC** | **0.8766** | 0.3177 | **0.8883** | 0.3293 |

> **Kesimpulan Ablasi**: Ketiadaan tes darah menyebabkan penurunan drastis pada F1-Score (dari ~0.806 menjadi ~0.382) dan Presisi (dari ~95.9% menjadi ~28.4%). Meskipun model non-invasif tetap mampu membedakan risiko umum (ROC-AUC ~0.838), data glukosa dan HbA1c terbukti mutlak diperlukan untuk deteksi klinis diabetes yang presisi tinggi.

---

## 9. Panduan Inferensi untuk Data Pasien Baru

Model dan pipeline preprocessing telah disimpan dan dapat dimuat kembali dengan mudah:

```python
import joblib
import pandas as pd
from catboost import CatBoostClassifier

# 1. Load Artefak LightGBM
lgb_model = joblib.load("models/lightgbm_diabetes.pkl")
lgb_preprocessor = joblib.load("models/preprocessor_lightgbm.pkl")
thresholds = joblib.load("models/model_thresholds.pkl")

# 2. Contoh Data Pasien Baru
new_patient = pd.DataFrame([{
    "gender": "Female",
    "age": 55.0,
    "hypertension": 1,
    "heart_disease": 0,
    "smoking_history": "never",
    "bmi": 28.5,
    "HbA1c_level": 6.8,
    "blood_glucose_level": 160.0
}])

# 3. Prediksi menggunakan LightGBM
X_patient_trans = lgb_preprocessor.transform(new_patient)
prob = lgb_model.predict_proba(X_patient_trans)[0, 1]
opt_threshold = thresholds["LightGBM"]
is_diabetic = int(prob >= opt_threshold)

print(f"Probabilitas Risiko Diabetes: {prob:.4f}")
print(f"Threshold Optimal: {opt_threshold:.4f}")
print(f"Hasil Diagnosis Prediktif: {'Risiko Diabetes Tinggi' if is_diabetic else 'Risiko Rendah'}")
```

---

## 10. Disclaimer Medis

> **PERINGATAN**: Proyek ini dikembangkan semata-mata untuk tujuan penelitian akademis, edukasi, dan eksplorasi Explainable Machine Learning. Model ini **bukan pengganti diagnosis medis resmi** oleh dokter atau tenaga kesehatan profesional bersertifikasi.
