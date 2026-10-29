# ==============================================================================
# Script de Inferencia de Fuga de Clientes (Customer Churn Predictor)
# Autor: Gustavo Bryan López Cosme | UNI - FIIS
# ==============================================================================

import os
import joblib
import pandas as pd
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_churn_pipeline.joblib")

def load_pipeline():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"No se encontró el modelo en {MODEL_PATH}. Ejecuta 'python train_pipeline.py' primero.")
    metadata = joblib.load(MODEL_PATH)
    return metadata["pipeline"], metadata["optimal_threshold"]

def predict_single_customer(customer_data: dict):
    pipeline, threshold = load_pipeline()
    df = pd.DataFrame([customer_data])
    proba = pipeline.predict_proba(df)[0, 1]
    is_churn = int(proba >= threshold)
    
    risk_level = "ALTO" if proba >= 0.50 else ("MEDIO" if proba >= threshold else "BAJO")
    return {
        "churn_probability": round(float(proba), 4),
        "predicted_churn": is_churn,
        "risk_level": risk_level,
        "decision_threshold": round(float(threshold), 3)
    }

if __name__ == "__main__":
    print("=== Predictor de Fuga de Clientes (Inferencia en Producción) ===")
    
    # Caso 1: Cliente de Alto Riesgo (Contrato mes a mes, 4 tickets de soporte, bajo uso)
    high_risk_client = {
        "region": "Lima",
        "contract_type": "Mes a Mes",
        "payment_method": "Efectivo/Ventanilla",
        "tenure_months": 4,
        "monthly_charges": 185.50,
        "total_charges": 742.00,
        "support_tickets": 4,
        "usage_score": 4.2
    }
    
    # Caso 2: Cliente Leal / Bajo Riesgo (Contrato bianual, 0 tickets, alto uso)
    low_risk_client = {
        "region": "Arequipa",
        "contract_type": "Bianual",
        "payment_method": "Débito Automático",
        "tenure_months": 36,
        "monthly_charges": 130.00,
        "total_charges": 4680.00,
        "support_tickets": 0,
        "usage_score": 9.1
    }

    res_high = predict_single_customer(high_risk_client)
    res_low = predict_single_customer(low_risk_client)

    print("\n[Cliente 1 - Evaluación]:")
    print(f"  * Probabilidad de Fuga: {res_high['churn_probability'] * 100:.1f}%")
    print(f"  * Nivel de Riesgo:       {res_high['risk_level']}")
    print(f"  * Acción Sugerida:       Intervención prioritaria con oferta de plan anual.")

    print("\n[Cliente 2 - Evaluación]:")
    print(f"  * Probabilidad de Fuga: {res_low['churn_probability'] * 100:.1f}%")
    print(f"  * Nivel de Riesgo:       {res_low['risk_level']}")
    print(f"  * Acción Sugerida:       Mantener comunicación estándar.")
