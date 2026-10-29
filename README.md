# Predictor de Fuga de Clientes (Customer Churn) con Comparativa y Explicabilidad SHAP

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-orange.svg)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-red.svg)](https://github.com/slundberg/shap)
[![Tests](https://img.shields.io/badge/Pytest-Passing-brightgreen.svg)](tests/)

**Autor:** Gustavo Bryan López Cosme  
**Institución:** Universidad Nacional de Ingeniería (FIIS UNI) | LabIAR  
**Especialización:** Machine Learning & Ciencia de Datos

---

## 📌 1. Problema de Negocio y Metodología

La predicción de fuga en servicios recurrentes enfrenta habitualmente dos retos técnicos:
1. **Desbalance de Clases:** La mayoría de los clientes permanece (~83%), lo que sesga los clasificadores estándar hacia la clase mayoritaria.
2. **El Problema de la "Caja Negra":** Los equipos comerciales desconfían de modelos complejos si no pueden justificar la razón específica por la cual un cliente fue catalogado como de alto riesgo.

### Arquitectura de la Solución:
* Preprocesamiento modular (`ColumnTransformer`) con escalado robusto y codificación one-hot sin fuga de datos (*data leakage*).
* Comparativa rigurosa mediante **5-Fold Stratified Cross-Validation** incorporando balanceo de pesos (*class weighting*).
* **Optimización del umbral de decisión** sobre la curva Precision-Recall, maximizando la detección de fugas (Recall).
* **Explicabilidad global y local con valores SHAP** (Shapley Additive Explanations).

```mermaid
flowchart LR
    A[Datos de Clientes] --> B[Pipeline Preprocesamiento]
    B --> C[5-Fold Stratified CV Benchmark]
    C --> D[Modelo Campeón Random Forest Balanced]
    D --> E[Calibración de Umbral Óptimo PR-Curve]
    E --> F[Inferencia Probabilística predict.py]
    D --> G[Explicabilidad SHAP en reports/figures/]
```

---

## 📊 2. Comparativa de Modelos (Cross-Validation 5 Folds)

| Algoritmo | ROC-AUC | PR-AUC | F1-Score | Recall (Sensibilidad) |
| :--- | :---: | :---: | :---: | :---: |
| **Regresión Logística (Balanced)** | 0.7601 | 0.3541 | 0.4357 | 85.4% |
| **Random Forest (Balanced) [Campeón]** | **0.7447** | **0.3316** | **0.4285** | **81.3%** |
| **Gradient Boosting Estándar** | 0.7299 | 0.3198 | 0.1543 | 9.7% |

### Resultados en Hold-Out Test Set (20% No Visto):
* **Umbral de Decisión Calibrado:** $0.302$ (en lugar del arbitrario $0.50$).
* **Sensibilidad / Recall de Detección:** **96.5%** de los clientes en riesgo son detectados a tiempo.
* **Brier Score (Calibración de Probabilidades):** $0.1911$.

---

## 🧠 3. Explicabilidad del Modelo con SHAP

El gráfico generado en `reports/figures/shap_feature_importance.png` revela la contribución marginal de cada variable:
1. **Tipo de Contrato (Mes a Mes):** Es el driver número 1 con mayor impacto positivo en la probabilidad de fuga (altos valores SHAP positivos).
2. **Tickets de Soporte Técnico:** Superar 2 tickets incrementa linealmente el riesgo de abandono.
3. **Usage Score (Nivel de Adopción):** Actúa como factor protector; clientes con alto score de uso presentan valores SHAP fuertemente negativos (retención).

---

## 🚀 4. Instalación y Uso

```bash
# 1. Clonar repositorio
git clone https://github.com/Gus7Ghost/churn-prediction-ml.git
cd churn-prediction-ml

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Entrenar pipeline y exportar modelo con SHAP
python train_pipeline.py

# 4. Ejecutar inferencia en producción con clientes de prueba
python predict.py

# 5. Ejecutar tests unitarios
pytest tests/
```
