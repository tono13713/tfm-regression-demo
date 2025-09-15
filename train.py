import argparse
import json
import pandas as pd
from tfm_model.pipeline import TFMRegressor, TrainConfig

def main():
    parser = argparse.ArgumentParser(description="Train a tabular regression model for the TFM.")
    parser.add_argument("--data", required=True, help="Path to CSV with training data")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument("--model", default="linear", choices=["linear", "ridge", "lasso"], help="Model type")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test size fraction")
    parser.add_argument("--no_scale", action="store_true", help="Disable numeric scaling")
    parser.add_argument("--out_dir", default="artifacts", help="Output directory for artifacts and metrics")
    args = parser.parse_args()

    # Leer dataset
    df = pd.read_csv(args.data)

    # Configuración de entrenamiento
    cfg = TrainConfig(
        target=args.target,
        model_type=args.model,
        test_size=args.test_size,
        scale_numeric=not args.no_scale,
    )

    # Entrenador
    trainer = TFMRegressor(cfg)
    result = trainer.fit(df)

    # Guardar artefactos y métricas
    import os
    os.makedirs(args.out_dir, exist_ok=True)
    from shutil import move
    move(result.model_path, f"{args.out_dir}/model.joblib")
    move(result.transformer_path, f"{args.out_dir}/preprocessor.joblib")

    with open(f"{args.out_dir}/metrics.json", "w") as f:
        json.dump(result.metrics, f, indent=2)

    with open(f"{args.out_dir}/features.json", "w") as f:
        json.dump(result.feature_names, f, indent=2)

    # Guardar columnas originales de entrada
    with open(f"{args.out_dir}/input_columns.json", "w") as f:
        json.dump(result.input_columns, f, indent=2)

    print("Saved:", args.out_dir)

if __name__ == "__main__":
    main()