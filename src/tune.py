from __future__ import annotations

import argparse
import json

from sklearn.ensemble import RandomForestClassifier

from src.config import load_config, project_root
from src.data import filter_rare_classes, load_recipe_data, make_splits
from src.features import build_pipeline
from src.metrics import calculate_metrics


def tune(config_path: str = "config.yaml"):
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError("Optuna is not installed. Run: pip install -r requirements.txt") from exc

    root = project_root()
    config = load_config(root / config_path)
    random_state = config["project"]["random_state"]
    features = config["features"]["numeric"]
    target = config["features"]["target"]
    space = config["tuning"]["param_space"]

    base_data = load_recipe_data(root / config["data"]["recipe_data_path"], config["data"]["encoding"])

    def objective(trial: optuna.Trial) -> float:
        threshold = trial.suggest_categorical("min_class_count", config["tuning"]["thresholds"])
        data = filter_rare_classes(base_data, target, threshold)
        x_train, x_val, _, y_train, y_val, _ = make_splits(
            data,
            features,
            target,
            random_state,
            config["data"]["test_size"],
            config["data"]["validation_size_from_temp"],
        )
        params = {
            "n_estimators": trial.suggest_categorical("n_estimators", space["n_estimators"]),
            "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", space["min_samples_leaf"]),
            "max_depth": trial.suggest_categorical("max_depth", space["max_depth"]),
            "class_weight": trial.suggest_categorical("class_weight", space["class_weight"]),
            "random_state": random_state,
            "n_jobs": -1,
        }
        pipeline = build_pipeline(RandomForestClassifier(**params), features)
        pipeline.fit(x_train, y_train)
        pred = pipeline.predict(x_val)
        return calculate_metrics(y_val, pred)["macro_f1"]

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=config["tuning"]["n_trials"])
    print("Best value:", study.best_value)
    print("Best params:")
    print(json.dumps(study.best_params, indent=2))
    return study


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    tune(args.config)


if __name__ == "__main__":
    main()
