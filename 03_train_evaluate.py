"""
03_train_evaluate.py
Pelatihan & Evaluasi Empat Model Klasifikasi:
1. XGBoost (XGBClassifier)
2. Random Forest (RandomForestClassifier)
3. Gradient Boosting (GradientBoostingClassifier)
4. Support Vector Machine (SVC - RBF Kernel)

Protokol Evaluasi:
- Validasi Silang: Stratified 5-Fold Cross-Validation pada gabungan partisi Train + Internal (n=2.657).
- Penanganan Ketidakseimbangan Kelas: Membandingkan skenario Baseline (tanpa resampling)
  vs SMOTE (diterapkan di dalam setiap fold CV via imblearn.pipeline.Pipeline untuk mencegah data leakage).
- Evaluasi Akhir: Model terbaik (SMOTE Pipeline) dilatih ulang pada seluruh Train + Internal dan
  diuji pada partisi External (n=677) yang sepenuhnya terpisah (held-out test set).
- Metrik: Accuracy, Balanced Accuracy, Precision, Recall (Sensitivity), Specificity (Recall kelas 0),
  F1-Score (Binary & Macro), ROC-AUC, PR-AUC, dan Matthews Correlation Coefficient (MCC).
"""

import json
import os
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
os.makedirs("models", exist_ok=True)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def compute_metrics(y_true, y_pred, y_prob):
    """Menghitung metrik evaluasi komprehensif untuk klasifikasi biner tidak seimbang."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Precision_Mut": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall_Mut": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity_NonMut": float(specificity),
        "F1_Binary": float(f1_score(y_true, y_pred, zero_division=0)),
        "F1_Macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def get_models():
    """Mengembalikan dictionary 4 model klasifikasi yang telah dikonfigurasi secara reprodusibel."""
    return {
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            max_features="sqrt",
            random_state=RANDOM_STATE,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            probability=False,
            random_state=RANDOM_STATE,
        ),
    }


def get_score(model, X):
    """Mengambil skor probabilitas atau decision_function untuk ROC-AUC/PR-AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# 1. Memuat Data Terproses
print("=" * 70)
print("1. MEMUAT DATA TERPROSES")
print("=" * 70)
X_train = pd.read_parquet("processed/X_train.parquet").values
X_test = pd.read_parquet("processed/X_test.parquet").values
y_train = np.load("processed/y_train.npy")
y_test = np.load("processed/y_test.npy")
print(f"X_train: {X_train.shape}, y_train: {y_train.shape} (0={np.sum(y_train==0)}, 1={np.sum(y_train==1)})")
print(f"X_test : {X_test.shape},  y_test : {y_test.shape} (0={np.sum(y_test==0)}, 1={np.sum(y_test==1)})")

# 2. Validasi Silang 5-Fold: Baseline vs SMOTE
print("\n" + "=" * 70)
print("2. VALIDASI SILANG 5-FOLD (BASELINE VS SMOTE)")
print("=" * 70)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

cv_results = []
for use_smote in [False, True]:
    strategy_name = "SMOTE" if use_smote else "Baseline"
    print(f"\n--- Skenario: {strategy_name} ---")
    models = get_models()
    for name, clf in models.items():
        t0 = time.time()
        fold_metrics = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]

            if use_smote:
                pipe = ImbPipeline([
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    ("clf", clf),
                ])
            else:
                pipe = clf

            pipe.fit(X_tr, y_tr)
            y_val_pred = pipe.predict(X_val)
            y_val_prob = get_score(pipe, X_val)
            fold_metrics.append(compute_metrics(y_val, y_val_pred, y_val_prob))

        elapsed = time.time() - t0
        df_fold = pd.DataFrame(fold_metrics)
        mean_m = df_fold.mean().to_dict()
        std_m = df_fold.std().to_dict()
        row = {
            "Strategy": strategy_name,
            "Model": name,
            "Time_s": round(elapsed, 2),
        }
        for k in ["Accuracy", "Balanced_Accuracy", "Specificity_NonMut", "Recall_Mut", "F1_Macro", "ROC_AUC", "PR_AUC", "MCC"]:
            row[f"{k}_mean"] = round(mean_m[k], 4)
            row[f"{k}_std"] = round(std_m[k], 4)
        cv_results.append(row)
        print(
            f"  {name:18s} | BalAcc={mean_m['Balanced_Accuracy']:.4f}±{std_m['Balanced_Accuracy']:.4f} "
            f"| Spec={mean_m['Specificity_NonMut']:.4f} | ROC-AUC={mean_m['ROC_AUC']:.4f} "
            f"| MCC={mean_m['MCC']:.4f} ({elapsed:.1f}s)"
        )

df_cv = pd.DataFrame(cv_results)
df_cv.to_csv("results/cv_comparison_baseline_vs_smote.csv", index=False)

# 3. Pelatihan Model Final (SMOTE Pipeline) pada Seluruh Train+Internal & Uji External
print("\n" + "=" * 70)
print("3. PELATIHAN FINAL & EVALUASI PADA PARTISI EXTERNAL (HELD-OUT TEST)")
print("=" * 70)
ext_results = []
ext_probs = {}
ext_preds = {}

final_models = get_models()
for name, clf in final_models.items():
    t0 = time.time()
    pipe = ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", clf),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = get_score(pipe, X_test)
    elapsed = time.time() - t0

    m = compute_metrics(y_test, y_pred, y_prob)
    m["Model"] = name
    m["Train_Time_s"] = round(elapsed, 2)
    ext_results.append(m)
    ext_probs[name] = y_prob
    ext_preds[name] = y_pred

    # Simpan model final
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    joblib.dump(pipe, f"models/{safe_name}_smote_pipeline.joblib")

    print(
        f"  {name:18s} | Acc={m['Accuracy']:.4f} | BalAcc={m['Balanced_Accuracy']:.4f} "
        f"| Spec={m['Specificity_NonMut']:.4f} | F1-Macro={m['F1_Macro']:.4f} "
        f"| ROC-AUC={m['ROC_AUC']:.4f} | PR-AUC={m['PR_AUC']:.4f} | MCC={m['MCC']:.4f}"
    )

df_ext = pd.DataFrame(ext_results)
cols_order = [
    "Model", "Accuracy", "Balanced_Accuracy", "Precision_Mut", "Recall_Mut",
    "Specificity_NonMut", "F1_Binary", "F1_Macro", "ROC_AUC", "PR_AUC", "MCC",
    "TN", "FP", "FN", "TP", "Train_Time_s",
]
df_ext = df_ext[cols_order].sort_values(by="ROC_AUC", ascending=False)
df_ext.to_csv("results/external_test_results.csv", index=False)
np.savez("results/external_predictions.npz", y_test=y_test, **{k: v for k, v in ext_probs.items()})

# ======================================================================
# 4. VISUALISASI HASIL PEMODELAN
# ======================================================================

# Visualisasi 1: Perbandingan CV 5-Fold Baseline vs SMOTE (Balanced Accuracy & MCC)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
sns.barplot(
    data=df_cv, x="Model", y="Balanced_Accuracy_mean", hue="Strategy",
    palette={"Baseline": "#8da0cb", "SMOTE": "#fc8d62"}, edgecolor="black", ax=axes[0]
)
axes[0].set_title("5-Fold CV: Balanced Accuracy (Baseline vs SMOTE)", fontweight="bold")
axes[0].set_ylabel("Balanced Accuracy")
axes[0].set_ylim(0.5, 0.90)
axes[0].tick_params(axis="x", rotation=15)
for container in axes[0].containers:
    axes[0].bar_label(container, fmt="%.3f", fontsize=8.5, padding=2)

sns.barplot(
    data=df_cv, x="Model", y="Specificity_NonMut_mean", hue="Strategy",
    palette={"Baseline": "#8da0cb", "SMOTE": "#fc8d62"}, edgecolor="black", ax=axes[1]
)
axes[1].set_title("5-Fold CV: Specificity / Recall Kelas Minoritas Non-Mutagenik", fontweight="bold")
axes[1].set_ylabel("Specificity (True Negative Rate)")
axes[1].set_ylim(0.0, 0.85)
axes[1].tick_params(axis="x", rotation=15)
for container in axes[1].containers:
    axes[1].bar_label(container, fmt="%.3f", fontsize=8.5, padding=2)

plt.tight_layout()
plt.savefig("figures/model_01_cv_vs_baseline.png")
plt.close()

# Visualisasi 2: ROC Curve & Precision-Recall Curve pada External Test Set
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
palette = {"XGBoost": "#e41a1c", "Random Forest": "#377eb8", "Gradient Boosting": "#4daf4a", "SVM (RBF)": "#984ea3"}

for name, y_prob in ext_probs.items():
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", color=palette[name], lw=2.2)

    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap_val = average_precision_score(y_test, y_prob)
    axes[1].plot(rec, prec, label=f"{name} (PR-AUC = {ap_val:.4f})", color=palette[name], lw=2.2)

axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier (0.50)")
axes[0].set_title("Kurva ROC pada Partisi External (n=677)", fontweight="bold")
axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
axes[0].set_ylabel("True Positive Rate (Sensitivity)")
axes[0].legend(loc="lower right")

baseline_pr = np.mean(y_test)
axes[1].axhline(baseline_pr, color="k", linestyle="--", lw=1.2, label=f"Baseline ({baseline_pr:.3f})")
axes[1].set_title("Kurva Precision-Recall pada Partisi External (n=677)", fontweight="bold")
axes[1].set_xlabel("Recall (Sensitivity)")
axes[1].set_ylabel("Precision")
axes[1].legend(loc="lower left")

plt.tight_layout()
plt.savefig("figures/model_02_roc_pr_curves.png")
plt.close()

# Visualisasi 3: Confusion Matrix 2x2 Grid pada External Test Set
fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
axes = axes.flatten()
labels_cm = ["Non-Mutagenik (0)", "Mutagenik (1)"]
for idx, name in enumerate(df_ext["Model"]):
    cm = confusion_matrix(y_test, ext_preds[name])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=labels_cm, yticklabels=labels_cm,
        annot_kws={"size": 12, "weight": "bold"}, ax=axes[idx]
    )
    row_info = df_ext[df_ext["Model"] == name].iloc[0]
    axes[idx].set_title(
        f"{name}\n(BalAcc={row_info['Balanced_Accuracy']:.3f}, MCC={row_info['MCC']:.3f})",
        fontweight="bold"
    )
    axes[idx].set_xlabel("Prediksi")
    axes[idx].set_ylabel("Aktual")

plt.suptitle("Confusion Matrix Keempat Model pada Partisi External (n=677)", fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("figures/model_03_confusion_matrices.png")
plt.close()

# Visualisasi 4: Perbandingan Metrik Komprehensif pada External Test Set
metrics_to_plot = ["Accuracy", "Balanced_Accuracy", "F1_Macro", "ROC_AUC", "MCC"]
df_melt = df_ext.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metrik", value_name="Skor")
fig, ax = plt.subplots(figsize=(13, 5.5))
sns.barplot(data=df_melt, x="Metrik", y="Skor", hue="Model", palette=palette, edgecolor="black", ax=ax)
ax.set_title("Perbandingan Performa 4 Model pada Partisi External (Test Set)", fontweight="bold")
ax.set_ylim(0, 1.08)
ax.legend(title="Model", loc="upper right")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2, rotation=90)
plt.tight_layout()
plt.savefig("figures/model_04_metrics_comparison.png")
plt.close()

print("\nPelatihan dan evaluasi selesai. Semua hasil tersimpan di `results/`, `models/`, dan `figures/`.")
