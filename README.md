# Prediksi Mutagenisitas Senyawa Kimia Berbasis Deskriptor Molekuler (Ames Test QSAR)

Proyek *machine learning* dan bioinformatika untuk memprediksi potensi mutagenik senyawa kimia (uji *Ames* pada *Salmonella typhimurium*) menggunakan 1.360 deskriptor molekuler **Mordred**, penanganan ketidakseimbangan kelas dengan **SMOTE**, perbandingan empat algoritma klasifikasi (**XGBoost**, **Random Forest**, **Gradient Boosting**, **SVM-RBF**), serta interpretabilitas model menggunakan **SHAP**.

---

## Ringkasan Dataset

- **Nama Dataset**: *Ames Mutagenicity Dataset for Multi-Task Learning*
- **Sumber**: [Mendeley Data (DOI: 10.17632/ktc6gbfsbh.2)](https://doi.org/10.17632/ktc6gbfsbh.2)
- **Lisensi Dataset**: CC BY-NC 3.0
- **Ukuran**: 5.536 senyawa kimia × 1.360 deskriptor molekuler (*Mordred*)
- **Label Target**:
  - 5 strain *S. typhimurium*: `TA98`, `TA100`, `TA102`, `TA1535`, `TA1537`
  - Label konsensus: `Overall` (`1` = Mutagenik, `0` = Non-Mutagenik, `-1` = *Undefined*)
- **Partisi Resmi (`Partition`)**:
  - Data latih & validasi silang (`Train` + `Internal` dengan `Overall != -1`): **2.657 senyawa** (2.467 Mutagenik, 190 Non-Mutagenik; rasio 12,98:1)
  - Data uji terpisah / *held-out test set* (`External` dengan `Overall != -1`): **677 senyawa** (636 Mutagenik, 41 Non-Mutagenik; rasio 15,51:1)

> Detail asli dataset dari penulis dapat dilihat pada [README.txt](README.txt).

---

## Struktur Repositori

```text
├── 01_eda.py                  # Eksplorasi data, cek kualitas data, distribusi label, & PCA 2D
├── 02_preprocessing.py        # Filter Overall != -1, seleksi fitur, standardisasi, & ilustrasi SMOTE
├── 03_train_evaluate.py       # 5-Fold Stratified CV (Baseline vs SMOTE) & evaluasi External test set
├── 04_interpretability.py     # Analisis SHAP (TreeExplainer) global & lokal + konsensus fitur
├── 05_generate_docx.py        # Utilitas pembuat dokumen laporan (.docx)
├── ames_mutagenicity_data.csv # Dataset utama (Mendeley Data)
├── README.txt                 # Dokumentasi asli dari penyedia dataset
├── figures/                   # 14 visualisasi hasil EDA, preprocessing, pemodelan, & SHAP
├── models/                    # Pipeline model terlatih (.joblib)
├── processed/                 # Data terproses (train/test parquet, scaler, fitur terpilih)
└── results/                   # Ringkasan metrik evaluasi & top fitur SHAP (.csv / .json)
```

---

## Alur Metodologi

1. **Eksplorasi Data (`01_eda.py`)**: Pemeriksaan *missing values* (0), nilai tak hingga (0), pasangan garam (*salt pairs*), korelasi antar strain, deskriptor fisikokimia, dan proyeksi PCA 2D.
2. **Preprocessing (`02_preprocessing.py`)**:
   - Menyaring senyawa dengan label `Overall` valid (`0` atau `1`, total 3.334 senyawa).
   - Menghapus **26 fitur** bervarians nol dan **603 fitur** berkorelasi tinggi (`|r| > 0,95`) yang di-*fit* hanya pada data latih → tersisa **731 deskriptor**.
   - Standardisasi fitur (`StandardScaler`, *fit on train only*).
3. **Penanganan Ketidakseimbangan Kelas & Pemodelan (`03_train_evaluate.py`)**:
   - Penerapan **SMOTE** di dalam `imblearn.pipeline.Pipeline` pada setiap *fold* 5-Fold Stratified CV (mencegah *data leakage*).
   - Pelatihan 4 model: **XGBoost**, **Random Forest**, **Gradient Boosting**, dan **SVM (RBF)**.
4. **Interpretabilitas (`04_interpretability.py`)**:
   - Analisis kontribusi global & arah pengaruh fitur menggunakan **SHAP** (*TreeExplainer*) pada model terbaik (XGBoost), perbandingan konsensus fitur lintas model, dan *SHAP Waterfall* untuk penjelasan lokal.

---

## Hasil Utama (Partisi `External`, n = 677)

| Model | Accuracy | Balanced Accuracy | Specificity (Non-Mut) | Recall (Mut) | F1-Macro | ROC-AUC | PR-AUC | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0,9513** | 0,6888 | 0,3902 | **0,9874** | **0,7334** | **0,9426** | **0,9961** | **0,4872** |
| **Random Forest** | 0,9409 | 0,6947 | 0,4146 | 0,9748 | 0,7141 | 0,9306 | 0,9951 | 0,4314 |
| **Gradient Boosting** | 0,9335 | 0,6908 | 0,4146 | 0,9670 | 0,6975 | 0,9242 | 0,9947 | 0,3955 |
| **SVM (RBF)** | 0,9394 | **0,7168** | **0,4634** | 0,9701 | 0,7244 | 0,8965 | 0,9923 | 0,4493 |

### Cuplikan Visualisasi

| Kurva ROC & Precision-Recall (`External`) | SHAP Summary Beeswarm (Top 20 Deskriptor) |
| :---: | :---: |
| ![ROC & PR Curves](figures/model_02_roc_pr_curves.png) | ![SHAP Summary](figures/interp_01_shap_summary_beeswarm.png) |

---

## Cara Menjalankan (Reprodusibilitas)

Pastikan Python 3.10+ telah terpasang beserta pustaka berikut:

```bash
pip install pandas numpy scipy scikit-learn==1.8.0 xgboost imbalanced-learn shap matplotlib seaborn pyarrow joblib
```

Jalankan skrip secara berurutan (`RANDOM_STATE = 42`):

```bash
python 01_eda.py
python 02_preprocessing.py
python 03_train_evaluate.py
python 04_interpretability.py
```

---

## Sitasi Dataset

> Martínez, M. J., Sabando, M. V., Soto, A. J., Roca, C., Requena-Triguero, C., Campillo, N. E., Páez, J. A., & Ponzoni, I. (2022). *Ames Mutagenicity Dataset for Multi-Task Learning* (Version 2) [Data set]. Mendeley Data. https://doi.org/10.17632/ktc6gbfsbh.2
