from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


MODEL_MAP = {
    "linear": LinearRegression,
    "ridge": Ridge,
    "lasso": Lasso,
}


@dataclass
class TrainConfig:
    target: str
    model_type: str = "linear"
    test_size: float = 0.2
    random_state: int = 42
    scale_numeric: bool = True


@dataclass
class TrainResult:
    model_path: str
    transformer_path: str
    metrics: Dict[str, float]
    feature_names: List[str]
    input_columns: List[str]   # <-- NUEVO: columnas originales de entrada


def _infer_columns(df: pd.DataFrame, target: str) -> Tuple[List[str], List[str]]:
    X = df.drop(columns=[target])
    cat_cols = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype).startswith("category")]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return num_cols, cat_cols


def _build_preprocessor(num_cols: List[str], cat_cols: List[str], scale_numeric: bool) -> ColumnTransformer:
    num_steps = []
    num_steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(steps=num_steps)

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )
    return pre


class TFMRegressor:
    """End-to-end training & inference wrapper for a tabular regression model."""

    def __init__(self, config: TrainConfig):
        self.config = config
        self.model = None
        self.pre = None
        self.feature_names_ = None
        self.input_columns_ = None

    def fit(self, df: pd.DataFrame) -> TrainResult:
        cfg = self.config
        if cfg.target not in df.columns:
            raise ValueError(f"Target '{cfg.target}' not in columns: {list(df.columns)}")

        # Separar X/y y guardar columnas originales de entrada (orden incluido)
        X = df.drop(columns=[cfg.target])
        y = df[cfg.target].values
        self.input_columns_ = list(X.columns)

        num_cols, cat_cols = _infer_columns(df, cfg.target)
        self.pre = _build_preprocessor(num_cols, cat_cols, cfg.scale_numeric)

        ModelCls = MODEL_MAP.get(cfg.model_type, LinearRegression)
        self.model = ModelCls()

        pipeline = Pipeline(steps=[("pre", self.pre), ("model", self.model)])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=cfg.test_size, random_state=cfg.random_state
        )

        pipeline.fit(X_train, y_train)

        # Evaluate (RMSE sin 'squared' por compatibilidad)
        y_pred = pipeline.predict(X_test)
        metrics = {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "r2": float(r2_score(y_test, y_pred)),
        }

        # Nombres de features tras OHE (para transparencia)
        if len(cat_cols):
            ohe = pipeline.named_steps["pre"].named_transformers_["cat"].named_steps["ohe"]
            cat_feature_names = list(ohe.get_feature_names_out(cat_cols))
        else:
            cat_feature_names = []
        self.feature_names_ = num_cols + cat_feature_names

        # Guardar artefactos
        model_path = "model.joblib"
        transformer_path = "preprocessor.joblib"
        joblib.dump(pipeline.named_steps["model"], model_path)
        joblib.dump(pipeline.named_steps["pre"], transformer_path)

        return TrainResult(
            model_path=model_path,
            transformer_path=transformer_path,
            metrics=metrics,
            feature_names=self.feature_names_,
            input_columns=self.input_columns_,   # <-- devolver columnas originales
        )

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.pre is None:
            raise RuntimeError("Model not fitted. Load artifacts or fit first.")
        pipe = Pipeline(steps=[("pre", self.pre), ("model", self.model)])
        return pipe.predict(df)


def save_artifacts(model, preprocessor, out_dir: str = ".") -> Tuple[str, str]:
    model_path = f"{out_dir.rstrip('/')}/model.joblib"
    pre_path = f"{out_dir.rstrip('/')}/preprocessor.joblib"
    import joblib as _joblib
    _joblib.dump(model, model_path)
    _joblib.dump(preprocessor, pre_path)
    return model_path, pre_path


def load_artifacts(model_path: str, transformer_path: str):
    import joblib as _joblib
    model = _joblib.load(model_path)
    pre = _joblib.load(transformer_path)
    return model, pre


def evaluate_from_artifacts(model_path: str, transformer_path: str, df: pd.DataFrame, target: str) -> Dict[str, float]:
    model, pre = load_artifacts(model_path, transformer_path)
    X = df.drop(columns=[target])
    y = df[target].values
    pipe = Pipeline(steps=[("pre", pre), ("model", model)])
    y_pred = pipe.predict(X)
    return {
        "mae": float(mean_absolute_error(y, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),  # compatibilidad
        "r2": float(r2_score(y, y_pred)),
    }