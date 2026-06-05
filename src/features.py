from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                feature_columns,
            )
        ]
    )


def build_pipeline(model, feature_columns: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(feature_columns)),
            ("model", model),
        ]
    )
