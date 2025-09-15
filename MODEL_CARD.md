# Model Card – TFM Regressor

**Propósito**: Predicción de una variable continua a partir de variables tabulares (numéricas y categóricas).

## Datos
- **Origen**: (Describe el dataset del TFM)
- **Tamaño y partición**: train/test con `test_size` configurable (por defecto 0.2).
- **Preprocesado**: Imputación (mediana / moda), OneHotEncoder para categóricas, escalado opcional.

## Modelo
- Estimador: Linear / Ridge / Lasso (scikit-learn).
- Semilla: 42.
- Métricas: MAE, RMSE, R² (en `artifacts/metrics.json`).

## Limitaciones y riesgos
- Linealidad y multicolinealidad pueden afectar coeficientes.
- Las variables no vistas en entrenamiento se ignoran (handle_unknown=ignore).
- Drift de datos si cambia la distribución.

## Uso responsable
- No usar fuera del dominio de entrenamiento sin validación.
- Documentar supuestos y calidad de datos.
