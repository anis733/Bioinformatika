"""
02_preprocessing.py
Preprocessing & Analisis Penanganan Ketidakseimbangan Kelas.
Langkah-langkah:
1. Memfilter senyawa dengan label konsensus 'Overall' yang terdefinisi (0 atau 1).
2. Memisahkan data menjadi Training+Validation set ('Train' + 'Internal') dan
   Held-out Test set ('External') sesuai protokol resmi dataset (Martínez et al., 2022).
3. Menghapus fitur varians nol (konstan) berdasarkan data latih (fit only on train).
4. Menghapus fitur dengan korelasi sangat tinggi (|r| > 0.95) berdasarkan data latih
   untuk mengurangi multikolinearitas dan dimensi fitur (curse of dimensionality).
5. Standardisasi fitur (StandardScaler, fit only on train).
6. Menyimpan dataset hasil preprocessing ke folder `processed/` agar reprodusibel.
7. Visualisasi dampak reduksi dimensi dan ilustrasi penyeimbangan kelas (SMOTE).
"""

import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
CORR_THRESHOLD = 0.95
os.makedirs("processed", exist_ok=True)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

print("=" * 70)
print("1. MEMUAT & MEMFILTER DATASET (OVERALL != -1)")
print("=" * 70)
df = pd.read_csv("ames_mutagenicity_data.csv")
meta_cols = ["Id", "Name", "CAS", "SMILES RDKit"]
target_cols = ["TA98", "TA100", "TA102", "TA1535", "TA1537", "Overall"]
part_col = ["Partition"]
desc_cols = [c for c in df.columns if c not in meta_cols + target_cols + part_col]

df_valid = df[df["Overall"] != -1].copy().reset_index(drop=True)
train_mask = df_valid["Partition"].isin(["Train", "Internal"])
test_mask = df_valid["Partition"] == "External"

X_train_raw = df_valid.loc[train_mask, desc_cols].copy()
y_train = df_valid.loc[train_mask, "Overall"].astype(int).values
X_test_raw = df_valid.loc[test_mask, desc_cols].copy()
y_test = df_valid.loc[test_mask, "Overall"].astype(int).values

print(f"Total data valid ('Overall' 0/1) : {len(df_valid)}")
print(f"Train+Internal (CV)              : {len(X_train_raw)} "
      f"(0={np.sum(y_train==0)}, 1={np.sum(y_train==1)}, rasio={np.sum(y_train==1)/np.sum(y_train==0):.2f}:1)")
print(f"External (Held-out Test)         : {len(X_test_raw)} "
      f"(0={np.sum(y_test==0)}, 1={np.sum(y_test==1)}, rasio={np.sum(y_test==1)/np.sum(y_test==0):.2f}:1)")

print("\n" + "=" * 70)
print("2. SELEKSI FITUR: VARIANS NOL & KORELASI TINGGI (FIT ON TRAIN ONLY)")
print("=" * 70)
# 2a. VarianceThreshold (hapus fitur konstan)
vt = VarianceThreshold(threshold=0.0)
vt.fit(X_train_raw)
kept_vt_cols = [c for c, keep in zip(desc_cols, vt.get_support()) if keep]
removed_vt = len(desc_cols) - len(kept_vt_cols)
print(f"Fitur awal                      : {len(desc_cols)}")
print(f"Dihapus (varians nol)           : {removed_vt} -> tersisa {len(kept_vt_cols)}")

# 2b. Filter korelasi tinggi (|r| > 0.95) pada data latih
X_train_vt = X_train_raw[kept_vt_cols]
corr_matrix = X_train_vt.corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop_corr = [col for col in upper_tri.columns if any(upper_tri[col] > CORR_THRESHOLD)]
selected_cols = [c for c in kept_vt_cols if c not in to_drop_corr]
print(f"Dihapus (korelasi |r| > {CORR_THRESHOLD})   : {len(to_drop_corr)} -> tersisa {len(selected_cols)}")

# 3. Standardisasi (fit on train only)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw[selected_cols])
X_test_scaled = scaler.transform(X_test_raw[selected_cols])

X_train_df = pd.DataFrame(X_train_scaled, columns=selected_cols)
X_test_df = pd.DataFrame(X_test_scaled, columns=selected_cols)

# Simpan data terproses
X_train_df.to_parquet("processed/X_train.parquet", index=False)
X_test_df.to_parquet("processed/X_test.parquet", index=False)
np.save("processed/y_train.npy", y_train)
np.save("processed/y_test.npy", y_test)
joblib.dump(scaler, "processed/scaler.joblib")
with open("processed/selected_features.json", "w", encoding="utf-8") as f:
    json.dump(selected_cols, f, indent=2)

# 4. Ilustrasi Penanganan Ketidakseimbangan Kelas dengan SMOTE
# Catatan: Pada tahap pelatihan model, SMOTE diterapkan di dalam setiap fold CV (Pipeline)
# untuk mencegah data leakage. Di sini kita memvisualisasikan efek SMOTE pada data latih.
smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
print("\n" + "=" * 70)
print("3. ILUSTRASI PENYEIMBANGAN KELAS (SMOTE PADA TRAIN+INTERNAL)")
print("=" * 70)
print(f"Sebelum SMOTE : Non-Mutagenik (0)={np.sum(y_train==0)}, Mutagenik (1)={np.sum(y_train==1)}")
print(f"Sesudah SMOTE : Non-Mutagenik (0)={np.sum(y_train_smote==0)}, Mutagenik (1)={np.sum(y_train_smote==1)}")

# Visualisasi Preprocessing & SMOTE
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

# Panel A: Reduksi Dimensi Fitur
stages = ["Awal\n(Mordred)", "Setelah Filter\nVarians Nol", f"Setelah Filter\nKorelasi (|r|>{CORR_THRESHOLD})"]
counts_feat = [len(desc_cols), len(kept_vt_cols), len(selected_cols)]
bars = axes[0].bar(stages, counts_feat, color=["#8da0cb", "#66c2a5", "#fc8d62"], edgecolor="black", linewidth=0.6)
axes[0].set_title("Reduksi Dimensi Fitur Molekuler pada Data Latih", fontweight="bold")
axes[0].set_ylabel("Jumlah Deskriptor")
axes[0].set_ylim(0, max(counts_feat) * 1.15)
axes[0].bar_label(bars, fontsize=10, fontweight="bold", padding=3)

# Panel B: Penyeimbangan Kelas Sebelum vs Sesudah SMOTE
imb_df = pd.DataFrame({
    "Sebelum SMOTE": [np.sum(y_train == 0), np.sum(y_train == 1)],
    "Sesudah SMOTE": [np.sum(y_train_smote == 0), np.sum(y_train_smote == 1)],
}, index=["Non-Mutagenik (0)", "Mutagenik (1)"]).T
imb_df.plot(kind="bar", color=["#1b9e77", "#d95f02"], ax=axes[1], edgecolor="black", linewidth=0.6)
axes[1].set_title("Distribusi Kelas Data Latih Sebelum vs Sesudah SMOTE", fontweight="bold")
axes[1].set_ylabel("Jumlah Sampel")
axes[1].tick_params(axis="x", rotation=0)
axes[1].legend(title="Kelas")
for container in axes[1].containers:
    axes[1].bar_label(container, fontsize=9.5, fontweight="bold", padding=2)

plt.tight_layout()
plt.savefig("figures/prep_01_feature_reduction_and_smote.png")
plt.close()

# Simpan ringkasan preprocessing
prep_summary = {
    "n_valid_total": int(len(df_valid)),
    "n_train_internal": int(len(X_train_df)),
    "n_external_test": int(len(X_test_df)),
    "train_class_0": int(np.sum(y_train == 0)),
    "train_class_1": int(np.sum(y_train == 1)),
    "test_class_0": int(np.sum(y_test == 0)),
    "test_class_1": int(np.sum(y_test == 1)),
    "n_features_initial": len(desc_cols),
    "n_features_removed_zero_var": removed_vt,
    "n_features_removed_high_corr": len(to_drop_corr),
    "n_features_final": len(selected_cols),
    "corr_threshold": CORR_THRESHOLD,
}
with open("results/preprocessing_summary.json", "w", encoding="utf-8") as f:
    json.dump(prep_summary, f, indent=2)

print("\nPreprocessing selesai. File tersimpan di `processed/` dan `figures/prep_01_feature_reduction_and_smote.png`.")
