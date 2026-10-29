# ==============================================================================
# Pruebas Unitarias del Pipeline de Machine Learning
# Autor: Gustavo Bryan López Cosme | UNI - FIIS
# ==============================================================================

import pytest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from predict import load_pipeline, predict_single_customer

def test_pipeline_loaded():
    pipeline, threshold = load_pipeline()
    assert pipeline is not None
    assert 0.10 <= threshold <= 0.60

def test_inference_bounds():
    sample_client = {
        "region": "Lima",
        "contract_type": "Mes a Mes",
        "payment_method": "Tarjeta de Crédito",
        "tenure_months": 12,
        "monthly_charges": 120.0,
        "total_charges": 1440.0,
        "support_tickets": 1,
        "usage_score": 7.5
    }
    result = predict_single_customer(sample_client)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["predicted_churn"] in (0, 1)
    assert result["risk_level"] in ("ALTO", "MEDIO", "BAJO")

def test_high_risk_higher_than_low_risk():
    high_risk = {
        "region": "Lima", "contract_type": "Mes a Mes", "payment_method": "Efectivo/Ventanilla",
        "tenure_months": 2, "monthly_charges": 220.0, "total_charges": 440.0,
        "support_tickets": 6, "usage_score": 2.0
    }
    low_risk = {
        "region": "Arequipa", "contract_type": "Bianual", "payment_method": "Débito Automático",
        "tenure_months": 48, "monthly_charges": 110.0, "total_charges": 5280.0,
        "support_tickets": 0, "usage_score": 9.5
    }
    p_high = predict_single_customer(high_risk)["churn_probability"]
    p_low = predict_single_customer(low_risk)["churn_probability"]
    assert p_high > p_low, "El cliente de alto riesgo debe tener mayor probabilidad de fuga que el de bajo riesgo"
