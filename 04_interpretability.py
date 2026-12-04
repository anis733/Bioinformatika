"""
04_interpretability.py
Analisis Interpretabilitas Model (Global & Local Explainability):
1. SHAP (SHapley Additive exPlanations) menggunakan TreeExplainer pada model XGBoost terbaik
   untuk mengevaluasi kontribusi global dan arah pengaruh setiap deskriptor molekuler
   terhadap prediksi mutagenisitas pada partisi External (n=677).
2. Perbandingan konsensus Feature Importance antar 3 model berbasis pohon
   (XGBoost, Random Forest, Gradient Boosting).
3. Penjelasan lokal (SHAP Waterfall) untuk 2 contoh senyawa kontras pada partisi External:
   - True Positive (Senyawa Mutagenik yang diprediksi tepat)
   - True Negative (Senyawa Non-Mutagenik yang diprediksi tepat)
"""

import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

warnings.filterwarnings("ignore")

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

print("=" * 70)
print("1. MEMUAT MODEL TERLATIH & DATA EXTERNAL")
print("=" * 70)
X_test_df = pd.read_parquet("processed/X_test.parquet")
y_test = np.load("processed/y_test.npy")
with open("processed/selected_features.json", "r", encoding="utf-8") as f:
    feature_names = json.load(f)

xgb_pipe = joblib.load("models/xgboost_smote_pipeline.joblib")
rf_pipe = joblib.load("models/random_forest_smote_pipeline.joblib")
gb_pipe = joblib.load("models/gradient_boosting_smote_pipeline.joblib")

xgb_model = xgb_pipe.named_steps["clf"]
rf_model = rf_pipe.named_steps["clf"]
gb_model = gb_pipe.named_steps["clf"]

# 2. Menghitung Nilai SHAP pada Partisi External (n=677) menggunakan TreeExplainer
print("\n" + "=" * 70)
print("2. MENGHITUNG NILAI SHAP (XGBOOST TREE EXPLAINER)")
print("=" * 70)
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_test_df)
print(f"SHAP values shape: {shap_values.values.shape}")

# Hitung mean(|SHAP|) dan arah korelasi rata-rata
mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
# Korelasi antara nilai fitur dan nilai SHAP untuk mengetahui arah (positif = menaikkan risiko mutagenik)
corr_dir = []
for j in range(X_test_df.shape[1]):
    xj = X_test_df.iloc[:, j].values
    sj = shap_values.values[:, j]
    if np.std(xj) > 0 and np.std(sj) > 0:
        corr_dir.append(float(np.corrcoef(xj, sj)[0, 1]))
    else:
        corr_dir.append(0.0)

shap_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Abs_SHAP": mean_abs_shap,
    "Direction_Corr": corr_dir,
    "XGB_Importance": xgb_model.feature_importances_,
    "RF_Importance": rf_model.feature_importances_,
    "GB_Importance": gb_model.feature_importances_,
}).sort_values(by="Mean_Abs_SHAP", ascending=False)

shap_df.head(20).to_csv("results/shap_top20_features.csv", index=False)
print("\nTop 15 Deskriptor Molekuler Berdasarkan Mean |SHAP|:")
print(shap_df.head(15)[["Feature", "Mean_Abs_SHAP", "Direction_Corr", "XGB_Importance", "RF_Importance"]].to_string(index=False))

# Visualisasi 1: SHAP Summary Beeswarm Plot (Top 20)
plt.figure(figsize=(10, 7.5))
shap.summary_plot(shap_values.values, X_test_df, max_display=20, show=False)
plt.title("SHAP Summary Plot (Beeswarm): Top 20 Deskriptor Molekuler (XGBoost)", fontweight="bold", pad=14)
plt.tight_layout()
plt.savefig("figures/interp_01_shap_summary_beeswarm.png")
plt.close()

# Visualisasi 2: SHAP Mean |SHAP| Bar Plot (Top 20)
top20 = shap_df.head(20).iloc[::-1]
colors_dir = ["#d95f02" if c >= 0 else "#1b9e77" for c in top20["Direction_Corr"]]
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(top20["Feature"], top20["Mean_Abs_SHAP"], color=colors_dir, edgecolor="black", linewidth=0.5)
ax.set_title("Top 20 Deskriptor Molekuler Paling Berpengaruh (Mean |SHAP|)\nOranye: Nilai tinggi -> Risiko Mutagenik | Hijau: Nilai tinggi -> Non-Mutagenik", fontweight="bold")
ax.set_xlabel("Mean |SHAP value| (Rata-rata Dampak pada Log-Odds)")
plt.tight_layout()
plt.savefig("figures/interp_02_shap_bar_importance.png")
plt.close()

# Visualisasi 3: Perbandingan Konsensus Feature Importance (XGBoost vs RF vs GB)
top15_feats = shap_df.head(15)["Feature"].tolist()
comp_df = shap_df[shap_df["Feature"].isin(top15_feats)].set_index("Feature").loc[top15_feats[::-1]]
# Normalisasi masing-masing kolom importance ke [0, 1] untuk perbandingan visual yang adil
comp_norm = comp_df[["Mean_Abs_SHAP", "RF_Importance", "GB_Importance"]].copy()
comp_norm.columns = ["XGBoost (SHAP)", "Random Forest (Gini)", "Gradient Boosting (Impurity)"]
for col in comp_norm.columns:
    comp_norm[col] = comp_norm[col] / comp_norm[col].max()

fig, ax = plt.subplots(figsize=(10.5, 7))
comp_norm.plot(kind="barh", ax=ax, width=0.78, color=["#e41a1c", "#377eb8", "#4daf4a"], edgecolor="black", linewidth=0.4)
ax.set_title("Konsensus Relatif Top 15 Deskriptor Penting Antar Model Tree-Based", fontweight="bold")
ax.set_xlabel("Skor Kepentingan Relatif (Ternormalisasi 0 - 1)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("figures/interp_03_model_feature_importance_comparison.png")
plt.close()

# Visualisasi 4: Local Explainability (SHAP Waterfall untuk 2 Sampel Kontras)
y_prob_xgb = xgb_pipe.predict_proba(X_test_df.values)[:, 1]
y_pred_xgb = xgb_pipe.predict(X_test_df.values)

# Ambil sampel True Positive dengan probabilitas tertinggi & True Negative dengan probabilitas terendah
tp_indices = np.where((y_test == 1) & (y_pred_xgb == 1))[0]
tn_indices = np.where((y_test == 0) & (y_pred_xgb == 0))[0]
best_tp_idx = tp_indices[np.argmax(y_prob_xgb[tp_indices])]
best_tn_idx = tn_indices[np.argmin(y_prob_xgb[tn_indices])]

# Ambil metadata senyawa asli untuk keterangan
df_orig = pd.read_csv("ames_mutagenicity_data.csv")
df_ext_meta = df_orig[(df_orig["Overall"] != -1) & (df_orig["Partition"] == "External")].reset_index(drop=True)
tp_name = df_ext_meta.loc[best_tp_idx, "Name"]
tn_name = df_ext_meta.loc[best_tn_idx, "Name"]
print(f"\nContoh Lokal TP (Mutagenik)     : idx={best_tp_idx}, Name='{tp_name}', Prob={y_prob_xgb[best_tp_idx]:.4f}")
print(f"Contoh Lokal TN (Non-Mutagenik) : idx={best_tn_idx}, Name='{tn_name}', Prob={y_prob_xgb[best_tn_idx]:.4f}")

fig = plt.figure(figsize=(10, 5.5))
shap.plots.waterfall(shap_values[best_tp_idx], max_display=12, show=False)
plt.title(f"Penjelasan Lokal (SHAP Waterfall) - True Positive (Mutagenik)\nSenyawa: {tp_name} (Prob={y_prob_xgb[best_tp_idx]:.3f})", fontweight="bold")
plt.tight_layout()
plt.savefig("figures/interp_04a_shap_waterfall_tp.png")
plt.close()

fig = plt.figure(figsize=(10, 5.5))
shap.plots.waterfall(shap_values[best_tn_idx], max_display=12, show=False)
plt.title(f"Penjelasan Lokal (SHAP Waterfall) - True Negative (Non-Mutagenik)\nSenyawa: {tn_name} (Prob={y_prob_xgb[best_tn_idx]:.3f})", fontweight="bold")
plt.tight_layout()
plt.savefig("figures/interp_04b_shap_waterfall_tn.png")
plt.close()

print("\nAnalisis interpretabilitas selesai. Grafik tersimpan di `figures/` dan `results/shap_top20_features.csv`.")
