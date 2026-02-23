"""
===============================================================================
Predicting Unemployment Risk Using Socio-Economic Factors
===============================================================================
Algorithm : CatBoost Classifier
Dataset   : Sri Lanka Labour Force Survey (LFS) 2023 – 25% Sample
Target    : Employment Status (Employed vs Unemployed)
===============================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.2)

# ── Create output directories ────────────────────────────────────────────────
os.makedirs("plots", exist_ok=True)
os.makedirs("model", exist_ok=True)

# ═════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING & EXPLORATION
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("STEP 1: Loading & Exploring Data")
print("=" * 70)

df = pd.read_csv("LFS-2023-25-Percent-Data-Without-Computer.csv")

print(f"\n📊 Dataset shape : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"📅 Year          : {df['YEAR'].unique()}")
print(f"📍 Sectors       : {sorted(df['SECTOR'].dropna().unique())}")

# ═════════════════════════════════════════════════════════════════════════════
# 2.  FEATURE SELECTION & TARGET CREATION
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 2: Feature Engineering & Target Creation")
print("=" * 70)

# ── Select relevant socio-economic features ──────────────────────────────
FEATURE_COLS = [
    "SECTOR",    # 1=Urban, 2=Rural, 3=Estate
    "SEX",       # 1=Male, 2=Female
    "AGE",       # Age in years (0-99)
    "ETH",       # Ethnicity (1=Sinhala, 2=Sri Lankan Tamil, 3=Indian Tamil, 4=Sri Lankan Moor, 5=Malay, 6=Burger, 9=Other)
    "REL",       # Religion (1=Buddhist, 2=Hindu, 3=Muslim, 4=Roman Catholic/Other Christians, 9=Other)
    "MARITAL",   # Marital status (1=Never Married, 2=Married, 3=Widowed, 4=Divorced, 5=Separated)
    "EDU",       # Education level (0=Studying/Studied Grade 1, 1-10=Passed Grade 1-10, 11=Passed G.C.E.(O/L), 12=Passed Grade 12, 13=Passed G.C.E.(A/L), 14=Passed G.A.Q./G.S.Q., 15=Degree, 16=Post Graduate, 17=Special educational Institutions, 19=No Schooling)
    "RSHIP",     # Relationship to head (1=Head, 2=Spouse, 3=Son/Daughter, 4=Parents, 5=Other Relative, 6=Domestic Servant, 7=Boarder, 9=Other)
    "CUEDU",     # Current education attendance (1=School, 2=University, 3=Other Institution, 4=Vocational/Technical, 5=Does not attend)
    "SIN",       # Sinhala literacy (1=Able to read and write, 2=Unable to read and write)
    "TAMIL",     # Tamil literacy (1=Able to read and write, 2=Unable to read and write)
    "ENG",       # English literacy (1=Able to read and write, 2=Unable to read and write)
]

TARGET_COL = "Q2"  # Activity status (per XML data dictionary): 1=Yes (worked at least 1 hour), 2=No (did not work)

# ── Filter to working-age population (15–64) with valid Q2 ──────────────
df_work = df.copy()

# Convert AGE to numeric, coerce errors
df_work["AGE"] = pd.to_numeric(df_work["AGE"], errors="coerce")

# Filter working age
df_work = df_work[(df_work["AGE"] >= 15) & (df_work["AGE"] <= 64)]

# Q2 indicates whether the person worked at least 1 hour during the reference week
# Per XML data dictionary (LKA-DCS-LFS-2023-V01.xml):
#   Q2 = 1 → Yes, worked at least 1 hour  (freq: 6764)
#   Q2 = 2 → No, did not work             (freq: 8466)
#   Sysmiss → Not applicable               (freq: 3707)
# We keep only rows where Q2 is 1 or 2 (valid responses)
df_work["Q2"] = pd.to_numeric(df_work["Q2"], errors="coerce")
df_work = df_work[df_work["Q2"].isin([1, 2])]

# Create binary target: 0 = Employed, 1 = Unemployed
# Q2=1 → Employed (worked at least 1 hour in reference week)
# Q2=2 → Not working (at risk of unemployment)
df_work["TARGET"] = (df_work["Q2"] != 1).astype(int)

print(f"\n✅ Working-age records (15-64): {len(df_work)}")
print(f"\n📊 Target Distribution:")
print(f"   Employed (0)   : {(df_work['TARGET'] == 0).sum()}")
print(f"   Unemployed (1) : {(df_work['TARGET'] == 1).sum()}")
print(f"   Ratio          : {df_work['TARGET'].mean():.2%} unemployed")

# ── Select and clean features ────────────────────────────────────────────
df_model = df_work[FEATURE_COLS + ["TARGET"]].copy()

# Convert all feature columns to numeric where possible
for col in FEATURE_COLS:
    df_model[col] = pd.to_numeric(df_model[col].astype(str).str.strip(), errors="coerce")

# Drop rows with missing feature values
df_model.dropna(inplace=True)
df_model.reset_index(drop=True, inplace=True)

print(f"\n✅ Final dataset after cleaning: {len(df_model)} rows")
print(f"\n📋 Feature Summary:")
for col in FEATURE_COLS:
    n_unique = df_model[col].nunique()
    print(f"   {col:10s} : {n_unique:3d} unique values | range [{df_model[col].min():.0f} – {df_model[col].max():.0f}]")

# ── Create age groups for better interpretability ────────────────────────
df_model["AGE_GROUP"] = pd.cut(
    df_model["AGE"],
    bins=[14, 24, 34, 44, 54, 64],
    labels=[1, 2, 3, 4, 5]  # 1=15-24, 2=25-34, 3=35-44, 4=45-54, 5=55-64
).astype(int)

FEATURE_COLS_FINAL = [
    "SECTOR", "SEX", "AGE", "AGE_GROUP", "ETH", "REL",
    "MARITAL", "EDU", "RSHIP", "CUEDU", "SIN", "TAMIL", "ENG"
]

# ── Save target distribution plot ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
counts = df_model["TARGET"].value_counts()
colors = ["#2ecc71", "#e74c3c"]
bars = ax.bar(["Employed", "Unemployed"], [counts[0], counts[1]], color=colors,
              edgecolor="white", linewidth=2)
for bar, count in zip(bars, [counts[0], counts[1]]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
            f"{count:,}\n({count / len(df_model):.1%})",
            ha="center", va="bottom", fontweight="bold", fontsize=12)
ax.set_title("Target Variable Distribution", fontsize=16, fontweight="bold")
ax.set_ylabel("Count", fontsize=13)
plt.tight_layout()
plt.savefig("plots/01_target_distribution.png", dpi=150)
plt.close()
print("\n📊 Saved: plots/01_target_distribution.png")

# ═════════════════════════════════════════════════════════════════════════════
# 3.  TRAIN / VALIDATION / TEST SPLIT
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 3: Data Splitting")
print("=" * 70)

X = df_model[FEATURE_COLS_FINAL]
y = df_model["TARGET"]

# 70% train, 15% validation, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
    # 0.176 of 0.85 ≈ 0.15 of total
)

print(f"\n   Training set   : {len(X_train):,} samples ({len(X_train)/len(X):.1%})")
print(f"   Validation set : {len(X_val):,} samples ({len(X_val)/len(X):.1%})")
print(f"   Test set       : {len(X_test):,} samples ({len(X_test)/len(X):.1%})")

# Class balance in each split
for name, ys in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    print(f"   {name} → Unemployed: {ys.mean():.2%}")

# ── Define categorical features for CatBoost ─────────────────────────────
cat_features = ["SECTOR", "SEX", "AGE_GROUP", "ETH", "REL", "MARITAL", "EDU", "RSHIP", "CUEDU", "SIN", "TAMIL", "ENG"]

# Convert categorical columns to int for CatBoost
for col in cat_features:
    X_train[col] = X_train[col].astype(int)
    X_val[col] = X_val[col].astype(int)
    X_test[col] = X_test[col].astype(int)

# ═════════════════════════════════════════════════════════════════════════════
# 4.  MODEL TRAINING (CatBoost)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 4: CatBoost Model Training")
print("=" * 70)

print("\n🔧 Hyperparameters:")
print("   iterations     : 1000")
print("   depth           : 6")
print("   learning_rate   : 0.05")
print("   l2_leaf_reg     : 3")
print("   auto_class_weights : Balanced (handles class imbalance)")
print("   eval_metric     : AUC")
print("   early_stopping  : 100 rounds")

model = CatBoostClassifier(
    iterations=1000,
    depth=6,
    learning_rate=0.05,
    l2_leaf_reg=3,
    auto_class_weights="Balanced",
    eval_metric="AUC",
    cat_features=cat_features,
    random_seed=42,
    verbose=100,
    early_stopping_rounds=100,
)

train_pool = Pool(X_train, y_train, cat_features=cat_features)
val_pool = Pool(X_val, y_val, cat_features=cat_features)

model.fit(train_pool, eval_set=val_pool, use_best_model=True)

print(f"\n✅ Best iteration: {model.get_best_iteration()}")

# ── Save the model ───────────────────────────────────────────────────────
model.save_model("model/catboost_model.cbm")
print("💾 Model saved: model/catboost_model.cbm")

# Also save feature names and categorical features for the app
joblib.dump({
    "feature_cols": FEATURE_COLS_FINAL,
    "cat_features": cat_features,
}, "model/model_meta.pkl")

# ═════════════════════════════════════════════════════════════════════════════
# 5.  MODEL EVALUATION
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 5: Model Evaluation on Test Set")
print("=" * 70)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print(f"\n{'Metric':<20} {'Value':>10}")
print("─" * 32)
print(f"{'Accuracy':<20} {acc:>10.4f}")
print(f"{'Precision':<20} {prec:>10.4f}")
print(f"{'Recall':<20} {rec:>10.4f}")
print(f"{'F1-Score':<20} {f1:>10.4f}")
print(f"{'AUC-ROC':<20} {auc:>10.4f}")

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Employed", "Unemployed"]))

# ── Save metrics to file ────────────────────────────────────────────────
metrics_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"],
    "Value": [acc, prec, rec, f1, auc]
})
metrics_df.to_csv("plots/metrics.csv", index=False)

# ── Confusion Matrix ────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Employed", "Unemployed"],
            yticklabels=["Employed", "Unemployed"],
            annot_kws={"size": 16}, linewidths=1, linecolor="white")
ax.set_xlabel("Predicted Label", fontsize=14)
ax.set_ylabel("True Label", fontsize=14)
ax.set_title("Confusion Matrix", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/02_confusion_matrix.png", dpi=150)
plt.close()
print("\n📊 Saved: plots/02_confusion_matrix.png")

# ── ROC Curve ────────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_proba)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color="#3498db", lw=2.5, label=f"CatBoost (AUC = {auc:.4f})")
ax.plot([0, 1], [0, 1], "--", color="#bdc3c7", lw=1.5, label="Random Baseline")
ax.fill_between(fpr, tpr, alpha=0.15, color="#3498db")
ax.set_xlabel("False Positive Rate", fontsize=13)
ax.set_ylabel("True Positive Rate", fontsize=13)
ax.set_title("ROC Curve", fontsize=16, fontweight="bold")
ax.legend(fontsize=12, loc="lower right")
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.01])
plt.tight_layout()
plt.savefig("plots/03_roc_curve.png", dpi=150)
plt.close()
print("📊 Saved: plots/03_roc_curve.png")

# ── Training vs Validation AUC Plot ──────────────────────────────────────
evals = model.get_evals_result()
# Auto-detect the metric key (CatBoost may use 'AUC', 'AUC:type=...', etc.)
metric_key = [k for k in evals["learn"].keys() if "AUC" in k.upper()]
metric_key = metric_key[0] if metric_key else list(evals["learn"].keys())[0]
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(evals["learn"][metric_key], label="Training AUC", color="#2ecc71", lw=2)
ax.plot(evals["validation"][metric_key], label="Validation AUC", color="#e74c3c", lw=2)
ax.set_xlabel("Iterations", fontsize=13)
ax.set_ylabel("AUC", fontsize=13)
ax.set_title("Training vs Validation AUC", fontsize=16, fontweight="bold")
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig("plots/04_training_curves.png", dpi=150)
plt.close()
print("📊 Saved: plots/04_training_curves.png")

# ── Feature Importance (built-in) ────────────────────────────────────────
importance = model.get_feature_importance()
feat_imp = pd.DataFrame({
    "Feature": FEATURE_COLS_FINAL,
    "Importance": importance
}).sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(feat_imp["Feature"], feat_imp["Importance"],
               color=plt.cm.viridis(np.linspace(0.3, 0.9, len(feat_imp))))
ax.set_xlabel("Importance Score", fontsize=13)
ax.set_title("CatBoost Feature Importance", fontsize=16, fontweight="bold")
for bar, val in zip(bars, feat_imp["Importance"]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}", va="center", fontsize=10)
plt.tight_layout()
plt.savefig("plots/05_feature_importance.png", dpi=150)
plt.close()
print("📊 Saved: plots/05_feature_importance.png")

# ── Save test data for XAI analysis ──────────────────────────────────────
X_test.to_csv("model/X_test.csv", index=False)
y_test.to_csv("model/y_test.csv", index=False)

print("\n" + "=" * 70)
print("✅ ALL STEPS COMPLETED SUCCESSFULLY!")
print("=" * 70)
print(f"\n📁 Outputs:")
print(f"   model/catboost_model.cbm    — Trained model")
print(f"   model/model_meta.pkl        — Feature metadata")
print(f"   model/X_test.csv            — Test features")
print(f"   model/y_test.csv            — Test labels")
print(f"   plots/01_target_distribution.png")
print(f"   plots/02_confusion_matrix.png")
print(f"   plots/03_roc_curve.png")
print(f"   plots/04_training_curves.png")
print(f"   plots/05_feature_importance.png")
print(f"   plots/metrics.csv")
