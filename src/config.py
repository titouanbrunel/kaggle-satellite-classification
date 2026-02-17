RANDOM_STATE = 42
N_SPLITS = 5

CHANGE_TYPE_MAP = {
    "Demolition": 0,
    "Road": 1,
    "Residential": 2,
    "Commercial": 3,
    "Industrial": 4,
    "Mega Projects": 5,
}

INVERSE_CHANGE_TYPE_MAP = {v: k for k, v in CHANGE_TYPE_MAP.items()}

URBAN_DENSITY_MAP = {
    "Dense Urban": 5,
    "Urban": 4,
    "Sparse Urban": 3,
    "Rural": 2,
    "N,A": 1,
}

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 40,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "multi:softmax",
    "num_class": 6,
    "n_jobs": -1,
}

EXCLUDED_PREFIXES = ("date", "change_status_date")
EXCLUDED_COLUMNS = {"geometry", "change_type", "index", "urban_type", "geography_type"}
