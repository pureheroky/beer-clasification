from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import joblib

from src.config import load_config, project_root
from src.data import filter_rare_classes, load_recipe_data, make_splits
from src.features import build_pipeline
from src.metrics import calculate_metrics
from src.models import build_model


def _maybe_start_mlflow(config: dict[str, Any]):
    if not config.get("mlflow", {}).get("enabled", False):
        return None
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    try:
        import mlflow
    except ImportError:
        print("MLflow is not installed. Skipping experiment tracking.")
        return None

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    return mlflow


def train(config_path: str = "config.yaml") -> dict[str, Any]:
    root = project_root()
    config = load_config(root / config_path)
    random_state = config["project"]["random_state"]
    features = config["features"]["numeric"]
    target = config["features"]["target"]

    data = load_recipe_data(root / config["data"]["recipe_data_path"], config["data"]["encoding"])
    data = filter_rare_classes(data, target, config["data"]["min_class_count"])
    splits = make_splits(
        data,
        features,
        target,
        random_state,
        config["data"]["test_size"],
        config["data"]["validation_size_from_temp"],
    )
    x_train, x_val, x_test, y_train, y_val, y_test = splits

    selected_model_key = config["training"]["selected_model"]
    model = build_model(config["models"][selected_model_key], random_state)
    pipeline = build_pipeline(model, features)
    pipeline.fit(x_train, y_train)

    predictions = {
        "train": pipeline.predict(x_train),
        "validation": pipeline.predict(x_val),
        "test": pipeline.predict(x_test),
    }
    metrics = {
        "train": calculate_metrics(y_train, predictions["train"]),
        "validation": calculate_metrics(y_val, predictions["validation"]),
        "test": calculate_metrics(y_test, predictions["test"]),
    }

    artifact_dir = root / config["artifacts"]["dir"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = root / config["artifacts"]["model_path"]
    metadata_path = root / config["artifacts"]["metadata_path"]
    metrics_path = root / config["artifacts"]["metrics_path"]

    joblib.dump(pipeline, model_path)
    metadata = {
        "dataset": "recipeData.csv",
        "rows": int(data.shape[0]),
        "classes": int(data[target].nunique()),
        "target": target,
        "features": features,
        "min_class_count": config["data"]["min_class_count"],
        "model": selected_model_key,
        "class_labels": sorted(data[target].unique().tolist()),
        "input_example": {
            "abv": 6.5,
            "ibu": 55.0,
            "ibu_missing": 0,
            "color": 8.0,
            "og": 1.060,
            "fg": 1.014,
            "boil_time": 60.0,
            "efficiency": 70.0,
            "boil_size": 25.0,
            "boil_gravity": 1.050,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    mlflow = _maybe_start_mlflow(config)
    if mlflow is not None:
        with mlflow.start_run(run_name=selected_model_key):
            mlflow.log_params(config["models"][selected_model_key]["params"])
            mlflow.log_param("min_class_count", config["data"]["min_class_count"])
            mlflow.log_param("rows", data.shape[0])
            mlflow.log_param("classes", data[target].nunique())
            for split, split_metrics in metrics.items():
                for metric_name, value in split_metrics.items():
                    mlflow.log_metric(f"{split}_{metric_name}", value)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

    print(f"Saved model: {model_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Saved metrics: {metrics_path}")
    print(json.dumps(metrics, indent=2))
    return {"metrics": metrics, "metadata": metadata}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
