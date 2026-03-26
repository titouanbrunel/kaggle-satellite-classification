# 🛰️ Satellite Image Change Classification

**🥈2nd place out of 50 teams** — Kaggle competition on multi-class classification of urban change types from satellite imagery and geospatial data.
---
## Task

Classify geographic zones into 6 change types (Demolition, Road, Residential, Commercial, Industrial, Mega Projects) using multi-temporal satellite image statistics and geometric features from GeoJSON polygons.

## Data

Place `train.geojson` and `test.geojson` in the `data/` directory.

## Usage

```bash
pip install -r requirements.txt
python main.py
```

Predictions are saved to `output/`.

## Research

Run individual experiments or all at once:

```bash
python research.py --experiment all
python research.py -e feature_importance
python research.py -e model_comparison
```

Available experiments: `feature_importance`, `feature_selection`, `hyperparameter_tuning`, `model_comparison`, `class_imbalance`, `overfitting_diagnostic`, `dimensionality_reduction`, `ensemble_stacking`, `confusion_matrix`, `learning_curves`.

Results (CSVs + plots) are saved to `results/<experiment_name>/`.

## Project structure

```
├── main.py              # Entry point: data → CV → train → predict → submit
├── research.py          # All research experiments (10 self-contained experiments)
├── src/
│   ├── config.py        # Constants, hyperparameters, label mappings
│   ├── data.py          # Data loading, preprocessing, scaling
│   ├── features.py      # Feature engineering (geometry, color, temporal, status)
│   ├── model.py         # XGBoost classifier with cross-validation
│   └── utils.py         # Submission saving
├── data/                # train.geojson, test.geojson (not tracked)
├── output/              # Generated submission CSVs
├── results/             # Research experiment outputs
└── requirements.txt
```
