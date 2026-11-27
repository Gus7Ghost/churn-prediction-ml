# Predictor de fuga de clientes con Scikit-Learn y SHAP

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-orange.svg)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-red.svg)](https://github.com/slundberg/shap)
[![Tests](https://img.shields.io/badge/Pytest-Passing-brightgreen.svg)](tests/)

Autor: Gustavo Bryan López Cosme (FIIS UNI | LabIAR)

Pipeline de clasificación binaria en Python para estimar probabilidad de cancelación (churn) cuando la clase positiva es minoritaria (~17%), ajustando el umbral de decisión sobre la curva Precision-Recall y explicando el peso de cada variable con valores SHAP.

## Diseño del pipeline

El dataset tiene cerca de 83% de clientes activos y 17% de bajas, por lo que usar el umbral por defecto de 0.50 deja pasar la mayoría de casos en riesgo. Para corregirlo, `train_pipeline.py` arma un `ColumnTransformer` sin fuga de datos entre entrenamiento y prueba, compara tres clasificadores mediante validación cruzada estratificada de 5 folds con `class_weight="balanced"`, calibra el corte óptimo sobre la curva Precision-Recall y exporta gráficos SHAP.

```mermaid
flowchart LR
    A[Datos de clientes] --> B[Preprocesamiento ColumnTransformer]
    B --> C[Validación cruzada estratificada 5 folds]
    C --> D[Random Forest Balanced]
    D --> E[Ajuste de umbral en PR-Curve]
    E --> F[predict.py]
    D --> G[Gráficos SHAP en reports/figures/]
```

## Comparativa en validación cruzada (5 folds)

| Modelo | ROC-AUC | PR-AUC | F1-Score | Recall |
| :--- | :---: | :---: | :---: | :---: |
| Regresión logística (balanced) | 0.7601 | 0.3541 | 0.4357 | 85.4% |
| Random Forest (balanced) | 0.7447 | 0.3316 | 0.4285 | 81.3% |
| Gradient Boosting base | 0.7299 | 0.3198 | 0.1543 | 9.7% |

Al evaluar el modelo seleccionado sobre el 20% de prueba reservado (hold-out) con el umbral ajustado en `0.302`:

* Recall en detección de fuga: 96.5%
* Brier Score: 0.1911

## Factores detectados con SHAP

Según `reports/figures/shap_feature_importance.png`, las tres señales con más peso en la predicción son:

1. **Contrato mes a mes:** empuja la probabilidad estimada de fuga hacia arriba frente a contratos anuales.
2. **Tickets de soporte:** superar dos reclamos técnicos eleva el riesgo en casi todos los perfiles.
3. **Usage Score:** un nivel alto de uso empuja la predicción hacia retención (valores SHAP negativos).

## Uso y pruebas

```bash
git clone https://github.com/Gus7Ghost/churn-prediction-ml.git
cd churn-prediction-ml
pip install -r requirements.txt
python train_pipeline.py
python predict.py
pytest tests/
```
