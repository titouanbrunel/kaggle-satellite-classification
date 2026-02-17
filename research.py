"""
Research experiments for satellite image change classification.
Each experiment is self-contained and can be run independently.

Usage:
    python research.py --experiment all
    python research.py --experiment feature_selection
    python research.py --experiment hyperparameter_tuning
    ...
"""

import argparse
import os
import warnings
from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel, RFE
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import xgboost as xgb

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

from src.data import DataPipeline
from src.config import RANDOM_STATE, N_SPLITS, XGBOOST_PARAMS, CHANGE_TYPE_MAP

RESULTS_DIR = "results"
TRAIN_PATH = "data/train.geojson"
TEST_PATH = "data/test.geojson"


# ============================================================================
#  Base class
# ============================================================================


class Experiment(ABC):
    """Base class for all experiments."""

    name: str = "base"

    def __init__(self):
        self.output_dir = os.path.join(RESULTS_DIR, self.name)
        os.makedirs(self.output_dir, exist_ok=True)

    def load_data(self) -> tuple:
        pipeline = DataPipeline()
        X, y, X_test, test_ids = pipeline.load_and_process(TRAIN_PATH, TEST_PATH)
        feature_names = np.array(pipeline.feature_columns)
        return X, y, X_test, test_ids, feature_names

    def cv_evaluate(self, model_fn, X, y, description="") -> list[float]:
        """Run stratified k-fold CV and return fold scores."""
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        scores = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = model_fn()
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            score = accuracy_score(y_val, y_pred)
            scores.append(score)

        mean, std = np.mean(scores), np.std(scores)
        print(f"  {description:<40s} — {mean:.4f} ± {std:.4f}")
        return scores

    def save_results(self, results: dict, filename: str = "results.csv"):
        df = pd.DataFrame(results)
        path = os.path.join(self.output_dir, filename)
        df.to_csv(path, index=False)
        print(f"  Saved: {path}")

    @abstractmethod
    def run(self):
        ...


# ============================================================================
#  1. Feature importance analysis
# ============================================================================


class FeatureImportanceExperiment(Experiment):
    """
    Train a baseline model and rank features by importance.
    Plots top-30 features and saves full ranking to CSV.
    """

    name = "feature_importance"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Feature Importance Analysis")
        print("=" * 70)

        X, y, _, _, feature_names = self.load_data()

        model = xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS)
        model.fit(X, y)

        importances = model.feature_importances_
        ranking = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)

        self.save_results(ranking, "feature_ranking.csv")

        # plot top 30
        top = ranking.head(30)
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.barh(top["feature"][::-1], top["importance"][::-1])
        ax.set_xlabel("Importance")
        ax.set_title("Top 30 Feature Importances (XGBoost)")
        plt.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "feature_importance.png"), dpi=150)
        plt.close()

        print(f"\n  Top 10 features:")
        for _, row in ranking.head(10).iterrows():
            print(f"    {row['feature']:<40s} {row['importance']:.4f}")


# ============================================================================
#  2. Feature selection
# ============================================================================


class FeatureSelectionExperiment(Experiment):
    """
    Compare feature selection strategies:
    - Importance thresholding (mean, median, 0.75*mean)
    - Recursive Feature Elimination (30%, 50%, 70%)
    - No selection (baseline)
    """

    name = "feature_selection"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Feature Selection")
        print("=" * 70)

        X, y, _, _, feature_names = self.load_data()

        # baseline
        baseline_fn = lambda: xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS)
        print(f"\n  All features ({X.shape[1]}):")
        self.cv_evaluate(baseline_fn, X, y, f"baseline ({X.shape[1]} features)")

        # importance-based selection
        print("\n  Importance thresholding:")
        selector_model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
        selector_model.fit(X, y)

        for threshold in ["mean", "median", "0.75*mean"]:
            selector = SelectFromModel(selector_model, threshold=threshold)
            X_sel = selector.fit_transform(X, y)
            n_sel = X_sel.shape[1]

            self.cv_evaluate(baseline_fn, X_sel, y, f"threshold={threshold} ({n_sel} features)")

        # RFE
        print("\n  Recursive Feature Elimination:")
        for ratio in [0.3, 0.5, 0.7]:
            n = max(1, int(X.shape[1] * ratio))
            rfe = RFE(
                estimator=RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
                n_features_to_select=n,
            )
            X_sel = rfe.fit_transform(X, y)
            self.cv_evaluate(baseline_fn, X_sel, y, f"RFE keep={ratio:.0%} ({n} features)")


# ============================================================================
#  3. Hyperparameter tuning
# ============================================================================


class HyperparameterTuningExperiment(Experiment):
    """
    Grid search over key XGBoost hyperparameters.
    Tests depth, learning rate, estimators, and regularization.
    """

    name = "hyperparameter_tuning"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Hyperparameter Tuning")
        print("=" * 70)

        X, y, _, _, _ = self.load_data()

        base = XGBOOST_PARAMS.copy()
        results = []

        # --- max_depth ---
        print("\n  Varying max_depth:")
        for depth in [10, 20, 30, 40, 50]:
            params = {**base, "max_depth": depth}
            fn = lambda p=params: xgb.XGBClassifier(random_state=RANDOM_STATE, **p)
            scores = self.cv_evaluate(fn, X, y, f"max_depth={depth}")
            results.append({"param": "max_depth", "value": depth, "mean": np.mean(scores), "std": np.std(scores)})

        # --- n_estimators ---
        print("\n  Varying n_estimators:")
        for n in [100, 200, 400, 600]:
            params = {**base, "n_estimators": n}
            fn = lambda p=params: xgb.XGBClassifier(random_state=RANDOM_STATE, **p)
            scores = self.cv_evaluate(fn, X, y, f"n_estimators={n}")
            results.append({"param": "n_estimators", "value": n, "mean": np.mean(scores), "std": np.std(scores)})

        # --- learning_rate ---
        print("\n  Varying learning_rate:")
        for lr in [0.01, 0.05, 0.1, 0.2]:
            params = {**base, "learning_rate": lr}
            fn = lambda p=params: xgb.XGBClassifier(random_state=RANDOM_STATE, **p)
            scores = self.cv_evaluate(fn, X, y, f"learning_rate={lr}")
            results.append({"param": "learning_rate", "value": lr, "mean": np.mean(scores), "std": np.std(scores)})

        # --- subsample ---
        print("\n  Varying subsample:")
        for ss in [0.6, 0.7, 0.8, 0.9, 1.0]:
            params = {**base, "subsample": ss}
            fn = lambda p=params: xgb.XGBClassifier(random_state=RANDOM_STATE, **p)
            scores = self.cv_evaluate(fn, X, y, f"subsample={ss}")
            results.append({"param": "subsample", "value": ss, "mean": np.mean(scores), "std": np.std(scores)})

        self.save_results(results, "tuning_results.csv")


# ============================================================================
#  4. Model comparison
# ============================================================================


class ModelComparisonExperiment(Experiment):
    """
    Compare different classifiers on the same feature set:
    - XGBoost (baseline)
    - Random Forest
    - Gradient Boosting
    - SVM (RBF kernel)
    """

    name = "model_comparison"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Model Comparison")
        print("=" * 70)

        X, y, _, _, _ = self.load_data()

        models = {
            "XGBoost": lambda: xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS),
            "RandomForest": lambda: RandomForestClassifier(
                n_estimators=200, max_depth=40, min_samples_split=5,
                random_state=RANDOM_STATE, n_jobs=-1,
            ),
            "GradientBoosting": lambda: GradientBoostingClassifier(
                n_estimators=200, max_depth=10, learning_rate=0.1,
                subsample=0.8, random_state=RANDOM_STATE,
            ),
            "SVM_RBF": lambda: SVC(kernel="rbf", C=10, gamma="scale", random_state=RANDOM_STATE),
        }

        results = []
        for name, fn in models.items():
            scores = self.cv_evaluate(fn, X, y, name)
            results.append({"model": name, "mean": np.mean(scores), "std": np.std(scores)})

        self.save_results(results, "model_comparison.csv")


# ============================================================================
#  5. Class imbalance strategies
# ============================================================================


class ClassImbalanceExperiment(Experiment):
    """
    Test strategies for handling minority classes (Industrial, Mega Projects):
    - Baseline (no resampling)
    - XGBoost with scale_pos_weight / sample_weight
    - Random Forest with class_weight='balanced'
    - Random Forest with custom class weights (boosted minority)
    Reports per-class F1 scores, not just accuracy.
    """

    name = "class_imbalance"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Class Imbalance Strategies")
        print("=" * 70)

        X, y, _, _, _ = self.load_data()

        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        strategies = {}

        # --- baseline XGBoost ---
        strategies["xgb_baseline"] = self._evaluate_strategy(
            lambda: xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS),
            X, y, skf,
        )

        # --- RF balanced ---
        strategies["rf_balanced"] = self._evaluate_strategy(
            lambda: RandomForestClassifier(
                n_estimators=200, max_depth=40, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1,
            ),
            X, y, skf,
        )

        # --- RF custom weights (boost Industrial 5x, Mega 5x) ---
        strategies["rf_boosted_minority"] = self._evaluate_strategy(
            lambda: RandomForestClassifier(
                n_estimators=300, max_depth=50, min_samples_split=3,
                class_weight={0: 1, 1: 1, 2: 1, 3: 1, 4: 5, 5: 5},
                random_state=RANDOM_STATE, n_jobs=-1,
            ),
            X, y, skf,
        )

        # --- print summary ---
        print("\n  Summary (macro F1 / accuracy):")
        for name, metrics in strategies.items():
            print(
                f"    {name:<30s} — F1={metrics['macro_f1']:.4f}  "
                f"Acc={metrics['accuracy']:.4f}  "
                f"F1_Industrial={metrics['f1_class_4']:.4f}  "
                f"F1_Mega={metrics['f1_class_5']:.4f}"
            )

    def _evaluate_strategy(self, model_fn, X, y, skf) -> dict:
        all_y_true, all_y_pred = [], []

        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = model_fn()
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)

            all_y_true.extend(y_val)
            all_y_pred.extend(y_pred)

        all_y_true = np.array(all_y_true)
        all_y_pred = np.array(all_y_pred)

        per_class_f1 = f1_score(all_y_true, all_y_pred, average=None, zero_division=0)

        return {
            "accuracy": accuracy_score(all_y_true, all_y_pred),
            "macro_f1": f1_score(all_y_true, all_y_pred, average="macro", zero_division=0),
            "f1_class_4": per_class_f1[4] if len(per_class_f1) > 4 else 0.0,
            "f1_class_5": per_class_f1[5] if len(per_class_f1) > 5 else 0.0,
        }


# ============================================================================
#  6. Overfitting diagnostic
# ============================================================================


class OverfittingDiagnosticExperiment(Experiment):
    """
    Measure train-val gap across folds to detect overfitting.
    Tests different regularization levels.
    """

    name = "overfitting_diagnostic"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Overfitting Diagnostic")
        print("=" * 70)

        X, y, _, _, _ = self.load_data()

        configs = {
            "baseline": XGBOOST_PARAMS,
            "shallow_trees": {**XGBOOST_PARAMS, "max_depth": 10},
            "strong_reg": {**XGBOOST_PARAMS, "reg_alpha": 1.0, "reg_lambda": 5.0, "gamma": 0.5},
            "low_lr_more_trees": {**XGBOOST_PARAMS, "learning_rate": 0.03, "n_estimators": 500},
            "aggressive_subsample": {**XGBOOST_PARAMS, "subsample": 0.6, "colsample_bytree": 0.6},
        }

        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        results = []

        for config_name, params in configs.items():
            train_scores, val_scores = [], []

            for train_idx, val_idx in skf.split(X, y):
                X_tr, X_val = X[train_idx], X[val_idx]
                y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

                model = xgb.XGBClassifier(random_state=RANDOM_STATE, **params)
                model.fit(X_tr, y_tr)

                train_scores.append(accuracy_score(y_tr, model.predict(X_tr)))
                val_scores.append(accuracy_score(y_val, model.predict(X_val)))

            gap = np.mean(train_scores) - np.mean(val_scores)
            results.append({
                "config": config_name,
                "train_acc": np.mean(train_scores),
                "val_acc": np.mean(val_scores),
                "gap": gap,
            })
            print(
                f"  {config_name:<30s} — train={np.mean(train_scores):.4f}  "
                f"val={np.mean(val_scores):.4f}  gap={gap:.4f}"
            )

        self.save_results(results, "overfitting_diagnostic.csv")


# ============================================================================
#  7. Dimensionality reduction
# ============================================================================


class DimensionalityReductionExperiment(Experiment):
    """
    Test PCA at various variance thresholds before classification.
    """

    name = "dimensionality_reduction"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Dimensionality Reduction (PCA)")
        print("=" * 70)

        X, y, _, _, _ = self.load_data()

        model_fn = lambda: xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS)

        print(f"\n  Baseline (no PCA, {X.shape[1]} dims):")
        self.cv_evaluate(model_fn, X, y, f"no PCA ({X.shape[1]} dims)")

        for variance in [0.80, 0.90, 0.95, 0.99]:
            pca = PCA(n_components=variance, random_state=RANDOM_STATE)
            X_pca = pca.fit_transform(X)
            n_comp = X_pca.shape[1]
            self.cv_evaluate(model_fn, X_pca, y, f"PCA {variance:.0%} variance ({n_comp} dims)")


# ============================================================================
#  8. Ensemble stacking
# ============================================================================


class EnsembleStackingExperiment(Experiment):
    """
    Stack XGBoost + RandomForest + GradientBoosting with a logistic
    regression meta-learner.
    """

    name = "ensemble_stacking"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Ensemble Stacking")
        print("=" * 70)

        X, y, _, _, _ = self.load_data()

        # baseline XGBoost
        xgb_fn = lambda: xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS)
        self.cv_evaluate(xgb_fn, X, y, "XGBoost alone")

        # stacking
        def stacking_fn():
            return StackingClassifier(
                estimators=[
                    ("xgb", xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS)),
                    ("rf", RandomForestClassifier(
                        n_estimators=200, max_depth=40,
                        random_state=RANDOM_STATE, n_jobs=-1,
                    )),
                    ("gb", GradientBoostingClassifier(
                        n_estimators=200, max_depth=10, learning_rate=0.1,
                        subsample=0.8, random_state=RANDOM_STATE,
                    )),
                ],
                final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                cv=3,
                n_jobs=-1,
            )

        self.cv_evaluate(stacking_fn, X, y, "Stacking (XGB+RF+GB → LR)")


# ============================================================================
#  9. Confusion matrix analysis
# ============================================================================


class ConfusionMatrixExperiment(Experiment):
    """
    Generate and save the full confusion matrix from CV predictions.
    Identifies which class pairs are most confused.
    """

    name = "confusion_matrix"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Confusion Matrix Analysis")
        print("=" * 70)

        X, y, _, _, _ = self.load_data()

        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        all_y_true, all_y_pred = [], []

        for train_idx, val_idx in skf.split(X, y):
            model = xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS)
            model.fit(X[train_idx], y.iloc[train_idx])
            preds = model.predict(X[val_idx])
            all_y_true.extend(y.iloc[val_idx])
            all_y_pred.extend(preds)

        labels = list(CHANGE_TYPE_MAP.keys())
        cm = confusion_matrix(all_y_true, all_y_pred)

        print(f"\n  Classification report:")
        print(classification_report(all_y_true, all_y_pred, target_names=labels))

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set(
            xticks=range(len(labels)), yticks=range(len(labels)),
            xticklabels=labels, yticklabels=labels,
            ylabel="True", xlabel="Predicted",
            title="Confusion Matrix (aggregated CV)",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")

        plt.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "confusion_matrix.png"), dpi=150)
        plt.close()


# ============================================================================
#  10. Learning curves
# ============================================================================


class LearningCurveExperiment(Experiment):
    """
    Plot accuracy vs training set size to check if more data would help.
    """

    name = "learning_curves"

    def run(self):
        print("\n" + "=" * 70)
        print("EXPERIMENT: Learning Curves")
        print("=" * 70)

        X, y, _, _, _ = self.load_data()

        fractions = [0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0]
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        results = []

        for frac in fractions:
            train_accs, val_accs = [], []

            for train_idx, val_idx in skf.split(X, y):
                n_samples = max(10, int(len(train_idx) * frac))
                sub_idx = train_idx[:n_samples]

                model = xgb.XGBClassifier(random_state=RANDOM_STATE, **XGBOOST_PARAMS)
                model.fit(X[sub_idx], y.iloc[sub_idx])

                train_accs.append(accuracy_score(y.iloc[sub_idx], model.predict(X[sub_idx])))
                val_accs.append(accuracy_score(y.iloc[val_idx], model.predict(X[val_idx])))

            results.append({
                "fraction": frac,
                "n_samples": int(len(X) * frac),
                "train_acc": np.mean(train_accs),
                "val_acc": np.mean(val_accs),
            })
            print(
                f"  {frac:.0%} data ({int(len(X) * frac)} samples) — "
                f"train={np.mean(train_accs):.4f}  val={np.mean(val_accs):.4f}"
            )

        self.save_results(results, "learning_curves.csv")

        # plot
        df = pd.DataFrame(results)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df["n_samples"], df["train_acc"], "o-", label="Train")
        ax.plot(df["n_samples"], df["val_acc"], "o-", label="Validation")
        ax.set_xlabel("Training samples")
        ax.set_ylabel("Accuracy")
        ax.set_title("Learning Curves")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "learning_curves.png"), dpi=150)
        plt.close()


# ============================================================================
#  Registry & CLI
# ============================================================================

EXPERIMENTS = {
    "feature_importance": FeatureImportanceExperiment,
    "feature_selection": FeatureSelectionExperiment,
    "hyperparameter_tuning": HyperparameterTuningExperiment,
    "model_comparison": ModelComparisonExperiment,
    "class_imbalance": ClassImbalanceExperiment,
    "overfitting_diagnostic": OverfittingDiagnosticExperiment,
    "dimensionality_reduction": DimensionalityReductionExperiment,
    "ensemble_stacking": EnsembleStackingExperiment,
    "confusion_matrix": ConfusionMatrixExperiment,
    "learning_curves": LearningCurveExperiment,
}


def main():
    parser = argparse.ArgumentParser(description="Run research experiments")
    parser.add_argument(
        "--experiment", "-e",
        type=str,
        default="all",
        choices=["all"] + list(EXPERIMENTS.keys()),
        help="Which experiment to run (default: all)",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.experiment == "all":
        for name, cls in EXPERIMENTS.items():
            cls().run()
    else:
        EXPERIMENTS[args.experiment]().run()


if __name__ == "__main__":
    main()
