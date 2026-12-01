import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ==========================================================
# PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Crop_recommendation.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# ==========================================================
# LOAD DATASET
# ==========================================================

print("=" * 70)
print("CROP RECOMMENDATION MODEL TRAINING")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(r'C:\Users\dell\Desktop\Crop_Recommendation\Crop_recommendation.csv')

print("Dataset Loaded Successfully.\n")

# ==========================================================
# DATA PREPROCESSING
# ==========================================================

print("=" * 70)
print("DATA PREPROCESSING")
print("=" * 70)

print("\nFirst 5 Rows\n")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Information")
df.info()

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Values")
print(df.duplicated().sum())

print("\nStatistical Summary")
print(df.describe())

print("\nCrop Labels")
print(df["label"].value_counts())

# ==========================================================
# CORRELATION HEATMAP
# ==========================================================

print("\nGenerating Correlation Heatmap...")

corr = df.drop("label", axis=1).corr()

plt.figure(figsize=(10, 8))

plt.imshow(corr, cmap="coolwarm")

plt.colorbar()

plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)

# Display values inside heatmap
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(
            j,
            i,
            f"{corr.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=10,
            color="black",
            fontweight="bold",
        )

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================================
# FEATURES & TARGET
# ==========================================================

X = df[
    [
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
    ]
]

y = df["label"]

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

print("Training Shape :", X_train.shape)
print("Testing Shape :", X_test.shape)

# ==========================================================
# RANDOM FOREST
# ==========================================================

print("\nTraining Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print(f"Random Forest Accuracy : {rf_accuracy*100:.2f}%")

print("\nClassification Report\n")

print(classification_report(y_test, rf_pred))

# ==========================================================
# RANDOM FOREST CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(y_test, rf_pred)

fig, ax = plt.subplots(figsize=(14, 14))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=rf_model.classes_,
)

disp.plot(ax=ax, xticks_rotation=90)

plt.title("Random Forest Confusion Matrix")

plt.tight_layout()

plt.show()

# ==========================================================
# GRADIENT BOOSTING
# ==========================================================

print("\nTraining Gradient Boosting...")

gb_model = GradientBoostingClassifier(
    n_estimators=100,
    random_state=42,
)

gb_model.fit(X_train, y_train)

gb_pred = gb_model.predict(X_test)

gb_accuracy = accuracy_score(y_test, gb_pred)

print(f"Gradient Boosting Accuracy : {gb_accuracy*100:.2f}%")

print("\nGradient Boosting Classification Report\n")

print(classification_report(y_test, gb_pred))

# ==========================================================
# GRADIENT BOOSTING CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(y_test, gb_pred)

fig, ax = plt.subplots(figsize=(14, 14))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=gb_model.classes_,
)

disp.plot(ax=ax, xticks_rotation=90)

plt.title("Gradient Boosting Confusion Matrix")

plt.tight_layout()

plt.show()

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": rf_model.feature_importances_,
    }
)

importance = importance.sort_values(
    by="Importance",
    ascending=False,
)

print("\nFeature Importance\n")

print(importance)

plt.figure(figsize=(8, 5))

bars = plt.bar(
    importance["Feature"],
    importance["Importance"],
)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.3f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

plt.xticks(rotation=45)

plt.xlabel("Features")
plt.ylabel("Importance")

plt.title("Feature Importance")

plt.tight_layout()

plt.show()

# ==========================================================
# SAVE MODELS
# ==========================================================

print("\nSaving Models...")

joblib.dump(
    rf_model,
    MODEL_DIR / "random_forest_model.pkl",
)

joblib.dump(
    gb_model,
    MODEL_DIR / "gradient_boost_model.pkl",
)

# ==========================================================
# SAVE METRICS
# ==========================================================

metrics = {
    "Random Forest Accuracy": float(rf_accuracy),
    "Gradient Boosting Accuracy": float(gb_accuracy),
}

with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nModels Saved Successfully.")
print("Metrics Saved Successfully.")

print("\nTraining Completed Successfully!")