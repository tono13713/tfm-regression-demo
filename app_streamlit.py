import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="TFM Regressor", layout="wide")
st.title("TFM – Modelo de Regresión (Demo)")

st.sidebar.header("Cargar artefactos")
model_path = st.sidebar.text_input("Ruta a model.joblib", "artifacts/model.joblib")
pre_path = st.sidebar.text_input("Ruta a preprocessor.joblib", "artifacts/preprocessor.joblib")
cols_path_default = "artifacts/input_columns.json"
cols_path = st.sidebar.text_input("Ruta a input_columns.json", cols_path_default)

uploaded = st.file_uploader("Sube un CSV con las variables explicativas", type=["csv"])

def safe_align(df_in: pd.DataFrame, expected_cols):
    # Añadir columnas faltantes como NaN y reordenar
    df = df_in.copy()
    for c in expected_cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[expected_cols]

if uploaded and model_path and pre_path:
    try:
        model = joblib.load(model_path)
        pre = joblib.load(pre_path)

        # Cargar columnas esperadas
        with open(cols_path, "r") as f:
            input_cols = json.load(f)

        user_df = pd.read_csv(uploaded)
        X_aligned = safe_align(user_df, input_cols)

        pipe = Pipeline(steps=[("pre", pre), ("model", model)])
        preds = pipe.predict(X_aligned)

        st.success(f"Predicciones generadas: {len(preds)} filas")
        out = user_df.copy()
        out["prediction"] = preds
        st.dataframe(out.head(200))

        st.download_button(
            "Descargar predicciones",
            out.to_csv(index=False),
            "predicciones.csv",
            "text/csv"
        )

        with st.expander("Detalles del modelo"):
            try:
                metrics = json.load(open("artifacts/metrics.json"))
                st.write("**Métricas (test set):**", metrics)
            except Exception:
                st.write("Métricas no disponibles.")
            try:
                features = json.load(open("artifacts/features.json"))
                st.write("**Features efectivas (tras OHE):**", features[:50], "…")
            except Exception:
                st.write("Features efectivas no disponibles.")

    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Carga el modelo y sube un CSV para obtener predicciones.")