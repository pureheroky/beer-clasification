from __future__ import annotations

import argparse
import json

import joblib
from sklearn.metrics import classification_report

from src.config import load_config, project_root
from src.data import filter_rare_classes, load_recipe_data, make_splits
from src.metrics import calculate_metrics


def evaluate(config_path: str = "config.yaml") -> dict:
    root = project_root()
    config = load_config(root / config_path)
    features = config["features"]["numeric"]
    target = config["features"]["target"]

    data = load_recipe_data(root / config["data"]["recipe_data_path"], config["data"]["encoding"])
    data = filter_rare_classes(data, target, config["data"]["min_class_count"])
    _, _, x_test, _, _, y_test = make_splits(
        data,
        features,
        target,
        config["project"]["random_state"],
        config["data"]["test_size"],
        config["data"]["validation_size_from_temp"],
    )

    model = joblib.load(root / config["artifacts"]["model_path"])
    pred = model.predict(x_test)
    metrics = calculate_metrics(y_test, pred)
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, pred, zero_division=0))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()
