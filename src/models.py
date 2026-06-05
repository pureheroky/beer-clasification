from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def build_model(model_config: dict, random_state: int):
    model_type = model_config["type"]
    params = dict(model_config.get("params", {}))
    params["random_state"] = random_state

    if model_type == "DecisionTreeClassifier":
        return DecisionTreeClassifier(**params)
    if model_type == "RandomForestClassifier":
        return RandomForestClassifier(**params)

    raise ValueError(f"Unsupported model type: {model_type}")
