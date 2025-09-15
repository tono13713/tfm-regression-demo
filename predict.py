import argparse
import pandas as pd
import joblib

def main():
    parser = argparse.ArgumentParser(description="Run batch predictions.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--preprocessor_path", required=True)
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", default="predictions.csv")
    args = parser.parse_args()

    model = joblib.load(args.model_path)
    pre = joblib.load(args.preprocessor_path)
    X = pd.read_csv(args.input_csv)

    from sklearn.pipeline import Pipeline
    pipe = Pipeline(steps=[("pre", pre), ("model", model)])
    preds = pipe.predict(X)

    out = X.copy()
    out["prediction"] = preds
    out.to_csv(args.output_csv, index=False)
    print("Wrote", args.output_csv)

if __name__ == "__main__":
    main()
