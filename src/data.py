from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


STYLE_FIXES = {
    "KÃ¶lsch": "Kölsch",
    "MÃ¤rzen / Oktoberfest": "Märzen / Oktoberfest",
    "BiÃ¨re de Garde": "Bière de Garde",
}

STYLE_NORMALIZATION = {
    "American Pale Ale (APA)": "American Pale Ale",
    "American Double / Imperial IPA": "Imperial IPA",
    "Double IPA": "Imperial IPA",
    "English India Pale Ale (IPA)": "English IPA",
    "German Pils": "German Pilsner (Pils)",
    "German Pilsener": "German Pilsner (Pils)",
    "Bohemian Pilsener": "Czech Premium Pale Lager",
    "Czech Pilsener": "Czech Premium Pale Lager",
    "Märzen / Oktoberfest": "Märzen",
    "Oktoberfest/Märzen": "Märzen",
    "Dusseldorf Altbier": "Düsseldorf Altbier",
    "Weizen/Weissbier": "Weissbier",
    "Hefeweizen": "Weissbier",
    "Saison / Farmhouse Ale": "Saison",
    "Milk / Sweet Stout": "Sweet Stout",
    "Fruit / Vegetable Beer": "Fruit Beer",
    "Spice  Herb  or Vegetable Beer": "Spice Herb or Vegetable Beer",
    "Spice, Herb, or Vegetable Beer": "Spice Herb or Vegetable Beer",
    "Extra Special / Strong Bitter (ESB)": "Extra Special/Strong Bitter (ESB)",
}


def clean_style_names(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().replace(STYLE_FIXES).replace(STYLE_NORMALIZATION)


def normalize_abv_to_percent(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where(values > 1, values * 100)


def remove_impossible_numeric_values(data: pd.DataFrame) -> pd.DataFrame:
    valid_ranges = {
        "abv": (0, 25),
        "ibu": (0, 200),
        "color": (0, 80),
        "og": (0.99, 1.20),
        "fg": (0.99, 1.08),
        "boil_time": (0, 180),
        "efficiency": (0, 100),
        "boil_size": (0, 200),
        "boil_gravity": (0.99, 1.20),
    }
    for column, (lower, upper) in valid_ranges.items():
        data.loc[(data[column] < lower) | (data[column] > upper), column] = np.nan
    return data


def load_recipe_data(path: str | Path, encoding: str = "latin1") -> pd.DataFrame:
    raw = pd.read_csv(path, encoding=encoding)
    data = raw.rename(
        columns={
            "Name": "beer_name",
            "Style": "style_name",
            "OG": "og",
            "FG": "fg",
            "ABV": "abv",
            "IBU": "ibu",
            "Color": "color",
            "BoilTime": "boil_time",
            "Efficiency": "efficiency",
            "BoilSize": "boil_size",
            "BoilGravity": "boil_gravity",
        }
    )[
        [
            "beer_name",
            "style_name",
            "abv",
            "ibu",
            "color",
            "og",
            "fg",
            "boil_time",
            "efficiency",
            "boil_size",
            "boil_gravity",
        ]
    ].copy()

    data = data.dropna(subset=["style_name"])
    data["style_name"] = clean_style_names(data["style_name"])
    data = data[data["style_name"] != "No Profile Selected"].copy()
    data["abv"] = normalize_abv_to_percent(data["abv"])
    data["ibu_missing"] = (data["ibu"].isna() | (data["ibu"] == 0)).astype(int)
    data.loc[data["ibu"] == 0, "ibu"] = np.nan
    return remove_impossible_numeric_values(data)


def filter_rare_classes(data: pd.DataFrame, target: str, min_class_count: int) -> pd.DataFrame:
    counts = data[target].value_counts()
    kept_classes = counts[counts >= min_class_count].index
    return data[data[target].isin(kept_classes)].copy()


def make_splits(
    data: pd.DataFrame,
    feature_columns: list[str],
    target: str,
    random_state: int,
    test_size: float,
    validation_size_from_temp: float,
):
    x = data[feature_columns]
    y = data[target]
    x_train, x_temp, y_train, y_temp = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=validation_size_from_temp,
        random_state=random_state,
        stratify=y_temp,
    )
    return x_train, x_val, x_test, y_train, y_val, y_test
