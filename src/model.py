import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold

from .config import RANDOM_STATE, N_SPLITS, XGBOOST_PARAMS


class ChangeClassifier:
    """XGBoost classifier for satellite image change-type prediction."""

    def __init__(self):
        self.model: xgb.XGBClassifier | None = None

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> list[float]:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = self._build_model()
            model.fit(X_train, y_train)

            y_pred = model.predict(X_val)
            score = accuracy_score(y_val, y_pred)
            fold_scores.append(score)

            print(f"Fold {fold} — Accuracy: {score:.4f}")
            print(classification_report(y_val, y_pred))

        mean, std = np.mean(fold_scores), np.std(fold_scores)
        print(f"\nCV score: {mean:.4f} ± {std:.4f}")
        return fold_scores

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model = self._build_model()
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predicting."
        return self.model.predict(X)

    @staticmethod
    def _build_model() -> xgb.XGBClassifier:
        return xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS)
