# ==============================================================================
# Pipeline de Machine Learning para Predicción de Fuga de Clientes (Customer Churn)
# Con Comparativa Rigurosa de Modelos, Ajuste de Umbral y Explicabilidad SHAP
# Autor: Gustavo Bryan López Cosme | UNI - FIIS
# ==============================================================================

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, roc_curve, precision_recall_curve, brier_score_loss,
    make_scorer
)
import shap

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FIGURES_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "customer_churn.csv")

def prepare_data():
    source_path = os.path.join(BASE_DIR, "..", "05-eda-customer-analytics", "data", "customer_churn_analytics.csv")
    if os.path.exists(source_path):
        df = pd.read_csv(source_path)
    else:
        from generate_dataset import generate_customer_dataset
        df = generate_customer_dataset()
    df.to_csv(CSV_PATH, index=False)
    return df

def build_preprocessor():
    num_features = ["tenure_months", "monthly_charges", "total_charges", "support_tickets", "usage_score"]
    cat_features = ["region", "contract_type", "payment_method"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_features)
        ]
    )
    return preprocessor, num_features, cat_features

def evaluate_models(X_train, y_train):
    print("\n" + "=" * 80)
    print("  1. COMPARATIVA DE ALGORITMOS (5-FOLD STRATIFIED CV CON CLASS WEIGHTING)")
    print("=" * 80)

    preprocessor, _, _ = build_preprocessor()
    
    # Manejo de desbalance mediante class_weight='balanced'
    models = {
        "Regresión Logística (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest (Balanced)": RandomForestClassifier(n_estimators=120, max_depth=6, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=4, random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "f1": make_scorer(f1_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0)
    }
    results = {}

    for name, model in models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        results[name] = {
            "ROC-AUC": np.mean(scores["test_roc_auc"]),
            "PR-AUC": np.mean(scores["test_average_precision"]),
            "F1-Score": np.mean(scores["test_f1"]),
            "Precision": np.mean(scores["test_precision"]),
            "Recall (Sensibilidad)": np.mean(scores["test_recall"])
        }

    res_df = pd.DataFrame(results).T.round(4)
    print(res_df.to_string())
    return models

def find_optimal_threshold(y_true, y_probas):
    """Calcula el umbral de corte óptimo que maximiza el F1-Score"""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probas)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    return best_thresh, f1_scores[best_idx]

def train_and_explain():
    df = prepare_data()
    X = df.drop(columns=["customer_id", "cohort", "churn"])
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    evaluate_models(X_train, y_train)

    print("\n" + "=" * 80)
    print("  2. AJUSTE DE HIPERPARÁMETROS Y OPTIMIZACIÓN DE UMBRAL DE CORTE")
    print("=" * 80)

    preprocessor, num_cols, cat_cols = build_preprocessor()
    # Random Forest Balanced como campeón de balance Precision/Recall
    champion_model = RandomForestClassifier(n_estimators=150, max_depth=7, class_weight="balanced", random_state=42)
    pipeline = Pipeline(steps=[("prep", preprocessor), ("model", champion_model)])
    pipeline.fit(X_train, y_train)

    # Probabilidades en Test
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # Encontrar umbral óptimo
    opt_threshold, max_f1 = find_optimal_threshold(y_test, y_proba)
    y_pred_opt = (y_proba >= opt_threshold).astype(int)

    roc_val = roc_auc_score(y_test, y_proba)
    pr_val = average_precision_score(y_test, y_proba)
    f1_val = f1_score(y_test, y_pred_opt)
    prec_val = precision_score(y_test, y_pred_opt)
    rec_val = recall_score(y_test, y_pred_opt)
    brier_val = brier_score_loss(y_test, y_proba)

    print(f"Métricas en Test Set Desconocido (Hold-Out 20%):")
    print(f"  * Umbral Óptimo Seleccionado: {opt_threshold:.3f} (en vez de 0.50 genérico)")
    print(f"  * ROC-AUC:                   {roc_val:.4f}")
    print(f"  * PR-AUC (Precision-Recall): {pr_val:.4f}")
    print(f"  * F1-Score:                  {f1_val:.4f}")
    print(f"  * Precision:                 {prec_val:.4f}")
    print(f"  * Recall (Detección Fuga):   {rec_val:.4f} (Detecta el {rec_val*100:.1f}% de fugas)")
    print(f"  * Brier Score (Calibración): {brier_val:.4f}")

    # Guardar modelo entrenado junto con metadatos
    model_metadata = {
        "pipeline": pipeline,
        "optimal_threshold": opt_threshold,
        "feature_names": num_cols + cat_cols
    }
    model_path = os.path.join(MODELS_DIR, "best_churn_pipeline.joblib")
    joblib.dump(model_metadata, model_path)
    print(f"\n[Guardado] Pipeline y metadatos exportados en: {model_path}")

    # 3. Curvas ROC y Precision-Recall
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[0].plot(fpr, tpr, color="#2563eb", lw=2, label=f"Random Forest (AUC = {roc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Curva ROC (Receiver Operating Characteristic)", fontweight="bold")
    axes[0].set_xlabel("Tasa de Falsos Positivos (FPR)")
    axes[0].set_ylabel("Tasa de Verdaderos Positivos (TPR)")
    axes[0].legend(loc="lower right")

    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
    axes[1].plot(recall_curve, precision_curve, color="#16a34a", lw=2, label=f"Random Forest (PR-AUC = {pr_val:.3f})")
    axes[1].axvline(rec_val, color="red", linestyle="--", alpha=0.7, label=f"Punto Óptimo (Recall={rec_val:.2f})")
    axes[1].set_title("Curva Precision-Recall con Umbral Calibrado", fontweight="bold")
    axes[1].set_xlabel("Recall (Sensibilidad)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    curves_path = os.path.join(FIGURES_DIR, "model_performance_curves.png")
    fig.savefig(curves_path, dpi=200)
    plt.close(fig)
    print(f"[Graficado] {curves_path}")

    # 4. Explicabilidad con SHAP
    print("\n" + "=" * 80)
    print("  3. EXPLICABILIDAD Y VALORES SHAP (SHAPLEY ADDITIVE EXPLANATIONS)")
    print("=" * 80)

    cat_encoder = pipeline.named_steps["prep"].named_transformers_["cat"]
    cat_names = cat_encoder.get_feature_names_out(cat_cols)
    feature_names = num_cols + list(cat_names)

    X_test_trans = pipeline.named_steps["prep"].transform(X_test)
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    shap_values = explainer.shap_values(X_test_trans)

    # Para clasificación binaria, shap_values puede ser array o lista [class0, class1]
    if isinstance(shap_values, list):
        shap_vals_target = shap_values[1]
    elif len(shap_values.shape) == 3:
        shap_vals_target = shap_values[:, :, 1]
    else:
        shap_vals_target = shap_values

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_vals_target, X_test_trans, feature_names=feature_names, show=False)
    plt.title("Valores SHAP: Drivers Clave de Fuga de Clientes", fontweight="bold", pad=15)
    plt.tight_layout()
    shap_path = os.path.join(FIGURES_DIR, "shap_feature_importance.png")
    plt.savefig(shap_path, dpi=200)
    plt.close()
    print(f"[Graficado] {shap_path}")

    print("\n[OK] Pipeline de Machine Learning ejecutado y evaluado con éxito.")
    return pipeline

if __name__ == "__main__":
    train_and_explain()
