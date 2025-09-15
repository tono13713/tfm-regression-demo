# TFM – Paquete ligero para productivizar un modelo de regresión

Este scaffold te permite **entrenar**, **guardar** y **servir** un modelo de regresión tabular con scikit-learn en minutos.

## 1) Instalación rápida (entorno local)
```bash
cd tfm_regression_prod
python -m venv .venv
source .venv/bin/activate  # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2) Entrenamiento
Asumiendo un CSV con la variable objetivo `y`:
```bash
python train.py --data data.csv --target y --model linear --test_size 0.2
```
Esto crea la carpeta `artifacts/` con:
- `model.joblib`
- `preprocessor.joblib`
- `metrics.json`
- `features.json`

## 3) Predicción por lote
```bash
python predict.py --model_path artifacts/model.joblib --preprocessor_path artifacts/preprocessor.joblib --input_csv nuevos.csv --output_csv preds.csv
```

## 4) Demo visual (Streamlit)
```bash
streamlit run app_streamlit.py
```
En la barra lateral, apunta a los artefactos y sube un CSV para obtener predicciones.

## 5) Integración en el TFM
Incluye:
- **Arquitectura**: preprocesador (imputación + OHE + escalado) + modelo (Linear/Ridge/Lasso).
- **Métricas**: MAE, RMSE y R² en `metrics.json`.
- **Trazabilidad**: `features.json` lista las columnas efectivas tras OHE.
- **Reproducibilidad**: fijamos `random_state` y guardamos artefactos.

> Si tu notebook ya entrena un modelo, simplemente exporta un CSV de entrenamiento y apunta `train.py` a ese dataset. 
> También puedes sustituir el estimador en `MODEL_MAP` si quieres otro algoritmo.

## 6) Estructura
```
tfm_regression_prod/
  ├─ tfm_model/
  │   ├─ __init__.py
  │   └─ pipeline.py
  ├─ train.py
  ├─ predict.py
  ├─ app_streamlit.py
  ├─ requirements.txt
  └─ README.md
```

## 7) FAQ
- **¿Variables categóricas?** Se codifican con OneHotEncoder automáticamente.
- **¿Escalado?** Por defecto sí, puedes desactivarlo con `--no_scale`.
- **¿Modelo?** `linear` (default), `ridge` o `lasso`.
