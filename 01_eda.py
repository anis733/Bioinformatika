"""
01_eda.py
Eksplorasi Data (Exploratory Data Analysis) untuk Dataset Ames Mutagenicity.
Sumber Dataset: Mendeley Data (DOI: 10.17632/ktc6gbfsbh.2)
Referensi: Martínez et al. (2022), Multi-Task Deep Neural Networks for Ames Mutagenicity Prediction.

Script ini melakukan:
1. Pemeriksaan dimensi, tipe data, missing values, nilai tak hingga (inf), dan fitur konstan/duplikat.
2. Pemeriksaan pasangan duplikat garam (salt pairs) yang dicatat pada README.txt.
3. Analisis distribusi label target 'Overall' dan 5 strain bakteri (TA98, TA100, TA102, TA1535, TA1537).
4. Analisis distribusi partisi (Train, Internal, External).
5. Analisis deskriptor fisikokimia utama (MW, SLogP, TopoPSA, nHBAcc, nHBDon, nAromAtom, nRing) pada kelas Mutagenik vs Non-Mutagenik.
6. Proyeksi PCA 2D pada fitur terstandarisasi untuk melihat separabilitas kelas secara visual.
7. Penyimpanan seluruh visualisasi ke folder `figures/` dan ringkasan ke `results/eda_summary.json`.
"""

import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Konfigurasi visualisasi & reprodusibilitas
RANDOM_STATE = 42
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

# 1. Memuat Dataset
print("=" * 70)
print("1. MEMUAT DATASET AMES MUTAGENICITY")
print("=" * 70)
df = pd.read_csv("ames_mutagenicity_data.csv")
print(f"Dimensi dataset: {df.shape[0]} baris x {df.shape[1]} kolom")

meta_cols = ["Id", "Name", "CAS", "SMILES RDKit"]
target_cols = ["TA98", "TA100", "TA102", "TA1535", "TA1537", "Overall"]
part_col = ["Partition"]
desc_cols = [c for c in df.columns if c not in meta_cols + target_cols + part_col]

print(f"Kolom metadata  : {len(meta_cols)} ({meta_cols})")
print(f"Kolom deskriptor: {len(desc_cols)}")
print(f"Kolom target    : {len(target_cols)} ({target_cols})")
print(f"Kolom partisi   : {part_col}")

# 2. Pemeriksaan Kualitas Data
print("\n" + "=" * 70)
print("2. PEMERIKSAAN KUALITAS DATA")
print("=" * 70)
n_missing_desc = int(df[desc_cols].isna().sum().sum())
n_missing_meta = df[meta_cols].isna().sum().to_dict()
n_inf_desc = int(np.isinf(df[desc_cols].values).sum())
n_dup_smiles = int(df["SMILES RDKit"].duplicated().sum())
zero_var_cols = [c for c in desc_cols if df[c].nunique(dropna=False) <= 1]

print(f"Missing values pada deskriptor : {n_missing_desc}")
print(f"Missing values pada metadata   : {n_missing_meta}")
print(f"Nilai Infinit (inf) deskriptor : {n_inf_desc}")
print(f"Duplikat SMILES RDKit          : {n_dup_smiles}")
print(f"Fitur varians nol (konstan)    : {len(zero_var_cols)}")

# Cek 3 pasangan garam dari README.txt
salt_pairs = [(440, 1226), (318, 1360), (2352, 2779)]
print("\nPemeriksaan pasangan garam (salt pairs) dari README.txt:")
salt_info = []
for id1, id2 in salt_pairs:
    sub = df[df["Id"].isin([id1, id2])][["Id", "Name", "Overall", "Partition"]]
    print(sub.to_string(index=False))
    salt_info.append(sub.to_dict(orient="records"))

# 3. Distribusi Label Target dan Partisi
print("\n" + "=" * 70)
print("3. DISTRIBUSI LABEL TARGET & PARTISI")
print("=" * 70)
label_dist = {}
for col in target_cols:
    counts = df[col].value_counts().to_dict()
    label_dist[col] = {int(k): int(v) for k, v in counts.items()}
    print(f"  {col:8s}: 1 (Mutagenik)={counts.get(1,0):4d}, "
          f"0 (Non-Mutagenik)={counts.get(0,0):4d}, "
          f"-1 (Undefined)={counts.get(-1,0):4d}")

part_overall = pd.crosstab(df["Partition"], df["Overall"], margins=True)
print("\nTabulasi Silang Partition vs Overall:")
print(part_overall)

# Visualisasi 1: Distribusi Label Target untuk Semua Strain & Overall
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

# Panel A: Stacked bar distribusi label per target
plot_df = pd.DataFrame(label_dist).T[["1" if "1" in label_dist["Overall"] else 1, 0, -1]]
plot_df.columns = ["Mutagenik (1)", "Non-Mutagenik (0)", "Undefined (-1)"]
colors = ["#d95f02", "#1b9e77", "#b3b3b3"]
plot_df.plot(kind="bar", stacked=True, color=colors, ax=axes[0], edgecolor="black", linewidth=0.5)
axes[0].set_title("Distribusi Label Target pada 5 Strain & Konsensus Overall", fontweight="bold")
axes[0].set_xlabel("Target Uji Ames")
axes[0].set_ylabel("Jumlah Senyawa")
axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(title="Label", loc="upper right")
for container in axes[0].containers:
    labels = [f"{int(v)}" if v > 150 else "" for v in container.datavalues]
    axes[0].bar_label(container, labels=labels, label_type="center", fontsize=8.5, color="white", fontweight="bold")

# Panel B: Distribusi Overall (Valid: 0 vs 1) per Partition
df_valid = df[df["Overall"] != -1].copy()
df_valid["Kelas"] = df_valid["Overall"].map({0: "Non-Mutagenik (0)", 1: "Mutagenik (1)"})
order_part = ["Train", "Internal", "External"]
ct_valid = pd.crosstab(df_valid["Partition"], df_valid["Kelas"]).loc[order_part]
ct_valid.plot(kind="bar", color=["#d95f02", "#1b9e77"], ax=axes[1], edgecolor="black", linewidth=0.5)
axes[1].set_title("Ketidakseimbangan Kelas 'Overall' (Valid) per Partisi", fontweight="bold")
axes[1].set_xlabel("Partisi Dataset")
axes[1].set_ylabel("Jumlah Senyawa")
axes[1].tick_params(axis="x", rotation=0)
axes[1].legend(title="Kelas")
for container in axes[1].containers:
    axes[1].bar_label(container, fontsize=9, fontweight="bold", padding=2)

plt.tight_layout()
plt.savefig("figures/eda_01_label_distribution.png")
plt.close()

# Visualisasi 2: Korelasi Antar Strain dan Overall (pada sampel yang terdefinisi)
fig, ax = plt.subplots(figsize=(7.5, 6))
corr_targets = df[target_cols].replace(-1, np.nan).corr(method="spearman")
mask = np.triu(np.ones_like(corr_targets, dtype=bool), k=1)
sns.heatmap(
    corr_targets,
    annot=True,
    fmt=".2f",
    cmap="RdYlBu_r",
    vmin=-0.2,
    vmax=1.0,
    center=0.4,
    square=True,
    linewidths=0.6,
    ax=ax,
)
ax.set_title("Korelasi Spearman Antar Strain Bakteri dan Konsensus Overall\n(Mengabaikan Nilai Undefined -1)", fontweight="bold")
plt.tight_layout()
plt.savefig("figures/eda_02_strain_correlation.png")
plt.close()

# 4. Analisis Deskriptor Fisikokimia Utama pada Data Valid (Overall 0 vs 1)
print("\n" + "=" * 70)
print("4. ANALISIS DESKRIPTOR FISIKOKIMIA UTAMA (OVERALL: 0 vs 1)")
print("=" * 70)
key_descs = [c for c in ["MW", "SLogP", "TopoPSA", "nHBAcc", "nHBDon", "nAromAtom", "nRing", "nHeavyAtom"] if c in df.columns]
print("Deskriptor terpilih:", key_descs)

desc_stats = df_valid.groupby("Kelas")[key_descs].agg(["mean", "median", "std"]).round(3)
print(desc_stats)

# Visualisasi 3: Distribusi Boxplot/Violin 6 Deskriptor Fisikokimia Utama
plot_descs = key_descs[:6]
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
for i, col in enumerate(plot_descs):
    sns.boxplot(
        data=df_valid,
        x="Kelas",
        y=col,
        hue="Kelas",
        palette={"Non-Mutagenik (0)": "#1b9e77", "Mutagenik (1)": "#d95f02"},
        legend=False,
        showfliers=False,
        ax=axes[i],
    )
    axes[i].set_title(f"Distribusi {col}", fontweight="bold")
    axes[i].set_xlabel("")
    axes[i].set_ylabel(col)
plt.suptitle("Perbandingan Deskriptor Fisikokimia Utama: Non-Mutagenik vs Mutagenik\n(Outlier ekstrem disembunyikan untuk kejelasan visual)", fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("figures/eda_03_physicochemical_boxplots.png")
plt.close()

# 5. Proyeksi PCA 2D pada Seluruh 1.360 Deskriptor (Data Valid)
print("\n" + "=" * 70)
print("5. PROYEKSI PCA 2D PADA 1.360 DESKRIPTOR MOLEKULER")
print("=" * 70)
X_valid = df_valid[desc_cols].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_valid)

pca = PCA(n_components=10, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
explained_var = pca.explained_variance_ratio_
print(f"Varians dijelaskan oleh PC1 & PC2: {explained_var[0]*100:.2f}% + {explained_var[1]*100:.2f}% = {(explained_var[0]+explained_var[1])*100:.2f}%")
print(f"Varians kumulatif 10 PC pertama  : {explained_var.sum()*100:.2f}%")

# Visualisasi 4: PCA 2D Scatter & Scree Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Scatter PC1 vs PC2
for label_val, label_name, color, alpha in [
    (1, "Mutagenik (1)", "#d95f02", 0.45),
    (0, "Non-Mutagenik (0)", "#1b9e77", 0.85),
]:
    idx = df_valid["Overall"].values == label_val
    axes[0].scatter(
        X_pca[idx, 0],
        X_pca[idx, 1],
        c=color,
        label=f"{label_name} (n={idx.sum()})",
        alpha=alpha,
        s=18,
        edgecolors="none",
    )
axes[0].set_title("Proyeksi PCA 2D Ruang Deskriptor Molekuler (Overall Valid)", fontweight="bold")
axes[0].set_xlabel(f"PC1 ({explained_var[0]*100:.2f}% varians)")
axes[0].set_ylabel(f"PC2 ({explained_var[1]*100:.2f}% varians)")
axes[0].set_xlim(np.percentile(X_pca[:, 0], 0.5), np.percentile(X_pca[:, 0], 99.5))
axes[0].set_ylim(np.percentile(X_pca[:, 1], 0.5), np.percentile(X_pca[:, 1], 99.5))
axes[0].legend(loc="upper right")

# Scree Plot
pcs = np.arange(1, 11)
axes[1].bar(pcs, explained_var * 100, color="#386cb0", alpha=0.85, label="Varians Individual")
axes[1].plot(pcs, np.cumsum(explained_var) * 100, color="#e7298a", marker="o", linewidth=2, label="Varians Kumulatif")
axes[1].set_title("Scree Plot: Varians yang Dijelaskan 10 Komponen Utama Pertama", fontweight="bold")
axes[1].set_xlabel("Principal Component (PC)")
axes[1].set_ylabel("Persentase Varians (%)")
axes[1].set_xticks(pcs)
axes[1].legend(loc="center right")

plt.tight_layout()
plt.savefig("figures/eda_04_pca_projection.png")
plt.close()

# Simpan ringkasan EDA ke JSON
eda_summary = {
    "n_rows": int(df.shape[0]),
    "n_cols": int(df.shape[1]),
    "n_descriptors": len(desc_cols),
    "n_missing_descriptors": n_missing_desc,
    "n_inf_descriptors": n_inf_desc,
    "n_duplicate_smiles": n_dup_smiles,
    "n_zero_variance_descriptors": len(zero_var_cols),
    "zero_variance_cols": zero_var_cols,
    "label_distribution": label_dist,
    "valid_overall_total": int(len(df_valid)),
    "valid_overall_counts": {
        "0_non_mutagenic": int((df_valid["Overall"] == 0).sum()),
        "1_mutagenic": int((df_valid["Overall"] == 1).sum()),
    },
    "imbalance_ratio_1_to_0": round(float((df_valid["Overall"] == 1).sum() / (df_valid["Overall"] == 0).sum()), 2),
    "pca_pc1_pc2_explained_pct": round(float((explained_var[0] + explained_var[1]) * 100), 2),
    "pca_10_pcs_cumulative_pct": round(float(explained_var.sum() * 100), 2),
}

with open("results/eda_summary.json", "w", encoding="utf-8") as f:
    json.dump(eda_summary, f, indent=2)

print("\nEDA selesai. Grafik tersimpan di `figures/` dan ringkasan di `results/eda_summary.json`.")
