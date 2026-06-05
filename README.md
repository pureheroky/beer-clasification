# Beer Style Classification

## Project Overview

This project predicts beer style from brewing recipe characteristics.

The model uses recipe-level features such as alcohol content, bitterness, color, original gravity, final gravity, boil time, efficiency, boil size, and boil gravity. The task is a multi-class classification problem where the target is `style_name`.

The project is built as an end-to-end introductory MLOps pipeline:

- exploratory notebook;
- modular training code;
- config-driven model settings;
- local MLflow experiment tracking;
- DVC artifact versioning stage;
- FastAPI serving endpoint.

## Why This Problem Matters

Beer recipe catalogues often contain style labels that are missing, inconsistent, or manually entered with errors. A style classifier can help with metadata enrichment, catalogue cleanup, and recipe recommendation systems.

The task is not trivial because many beer styles overlap in brewing characteristics. For example, pale ales, IPAs, amber ales, and specialty styles can have similar ABV and IBU ranges.

## Dataset

The final project uses a single consistent recipe-level dataset:

```text
data/recipeData.csv
```

`styleData.csv` is used only as metadata for inspection. It is not used as a model feature because style identifiers would leak information about the target.

After cleaning and filtering:

```text
Rows: 53,583
Classes: 35
Minimum class count: 500
```

The threshold of `500` was selected because it gives a practical balance between dataset size, number of classes, Macro F1, and project complexity.

## Target and Features

Target:

```text
style_name
```

Features:

```text
abv
ibu
ibu_missing
color
og
fg
boil_time
efficiency
boil_size
boil_gravity
```

The `ibu_missing` feature is added because missing or zero IBU values may contain useful information about how the recipe was recorded.

Missing numerical values are handled with median imputation inside the sklearn pipeline. No scaling is used because the models are tree-based.

## Modeling Approach

The baseline model is:

```text
DecisionTreeClassifier
```

The improved model is:

```text
RandomForestClassifier
```

The Random Forest uses a regularized configuration:

```text
n_estimators=300
min_samples_leaf=10
max_depth=20
class_weight="balanced_subsample"
```

The main metric is Macro F1-score because the target classes are imbalanced. Accuracy and Weighted F1 are reported as secondary metrics.

## Results

Final Random Forest metrics:

```text
Validation Macro F1: 0.3317
Test Macro F1: 0.3368
Test Accuracy: 0.4287
Test Weighted F1: 0.4315
```

The most important features are:

```text
color
ibu
abv
og
fg
```

This matches beer domain knowledge: beer styles are often defined by color, bitterness, alcohol strength, and gravity.

## Project Structure

```text
.
├── config.yaml
├── data/
│   ├── recipeData.csv
│   └── styleData.csv
├── notebooks/
│   └── 01_eda_baseline_model.ipynb
├── src/
│   ├── data.py
│   ├── evaluate.py
│   ├── features.py
│   ├── metrics.py
│   ├── models.py
│   ├── train.py
│   ├── tune.py
│   └── api/
│       ├── main.py
│       └── schemas.py
├── dvc.yaml
├── dvc.lock
└── requirements.txt
```

## Pipeline

The training pipeline:

1. Load `recipeData.csv`.
2. Clean and normalize style names.
3. Standardize ABV to percent format.
4. Create `ibu_missing`.
5. Remove impossible numeric values.
6. Remove classes with fewer than 500 examples.
7. Create stratified train / validation / test splits.
8. Train Decision Tree baseline.
9. Train Random Forest improvement.
10. Save model, metadata, and metrics.

The serving pipeline:

1. Load the saved sklearn pipeline.
2. Receive recipe features through FastAPI.
3. Return predicted `style_name`.
4. Return top class probabilities when available.

## Production Considerations

In production, this model would work best as a batch or catalogue enrichment service. New recipes could be scored when they are uploaded or periodically rescored when the model is retrained.

Important monitoring signals:

- distribution drift in `abv`, `ibu`, `color`, `og`, and `fg`;
- increase in missing IBU values;
- changes in predicted class distribution;
- growth of unknown or rare styles;
- disagreement between model prediction and manually assigned style.

The main limitation is that exact beer style classification is difficult because many styles naturally overlap. The model is useful for metadata support, not as a perfect style authority.

## How to Run

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

Download DVC-tracked data and model artifacts:

```bash
dvc pull
```

If artifacts are not available yet, train the model locally.

Train:

```bash
python -m src.train --config config.yaml
```

Evaluate:

```bash
python -m src.evaluate --config config.yaml
```

Run API:

```bash
uvicorn src.api.main:app --reload
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Example response:

```json
{
  "status": "ok"
}
```

Model metadata:

```bash
curl http://127.0.0.1:8000/metadata
```

This endpoint returns model metadata such as features, target classes, selected model, and saved evaluation metrics.

Prediction request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "abv": 6.5,
    "ibu": 55.0,
    "ibu_missing": 0,
    "color": 8.0,
    "og": 1.06,
    "fg": 1.014,
    "boil_time": 60.0,
    "efficiency": 70.0,
    "boil_size": 25.0,
    "boil_gravity": 1.05
  }'
```

Example response:

```json
{
  "style_name": "American IPA",
  "probability": 0.42,
  "top_predictions": [
    {
      "American IPA": 0.42
    },
    {
      "American Pale Ale": 0.18
    }
  ]
}
```
