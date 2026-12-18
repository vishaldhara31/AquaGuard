"""
Train a Random Forest classifier to predict water potability (Safe vs. Unsafe).

Usage:
    python src/train_model.py
"""

import os
import tempfile
from pathlib import Path

# Use non-interactive backend and writable cache dir for matplotlib
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Project paths (relative to the repository root)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "water_potability.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
CM_IMAGE_PATH = MODELS_DIR / "confusion_matrix.png"

# Exact feature columns expected by the model
FEATURE_COLUMNS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET_COLUMN = "Potability"


def train_and_evaluate() -> None:
    """Load dataset, train Random Forest pipeline, evaluate, and save artifacts."""
    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print("Missing values per column:")
    print(df.isnull().sum().to_string())
    print("\nClass distribution (0 = Unsafe, 1 = Safe):")
    print(df[TARGET_COLUMN].value_counts().to_string())

    # 2. Split features and target
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Stratified split keeps the same Safe/Unsafe ratio in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Build ML pipeline:
    #    - SimpleImputer(strategy="median") fills missing values using training medians
    #    - RandomForestClassifier(..., class_weight="balanced") handles class imbalance
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_split=4,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # 4. Train model
    print("\nTraining Random Forest model...")
    pipeline.fit(X_train, y_train)

    # 5. Evaluate on test set
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("\n--- Test Set Evaluation ---")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    # 6. Save confusion matrix plot
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Unsafe (0)", "Safe (1)"]
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("AquaGuard - Water Potability Confusion Matrix")
    plt.tight_layout()
    fig.savefig(CM_IMAGE_PATH, dpi=150)
    plt.close(fig)
    print(f"\nSaved confusion matrix to: {CM_IMAGE_PATH}")

    # 7. Save trained pipeline
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved trained model to   : {MODEL_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
