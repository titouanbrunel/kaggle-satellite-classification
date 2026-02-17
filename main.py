"""
Satellite Image Change Classification
Kaggle competition — 2nd place out of 50 teams.
"""

from src.data import DataPipeline
from src.model import ChangeClassifier
from src.utils import save_submission

TRAIN_PATH = "data/train.geojson"
TEST_PATH = "data/test.geojson"


def main():
    # --- data ---
    pipeline = DataPipeline()
    X_train, y_train, X_test, test_ids = pipeline.load_and_process(TRAIN_PATH, TEST_PATH)
    print(f"Features: {len(pipeline.feature_columns)}")

    # --- cross-validation ---
    classifier = ChangeClassifier()
    classifier.cross_validate(X_train, y_train)

    # --- train on full data & predict ---
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)

    # --- save ---
    save_submission(predictions, test_ids)


if __name__ == "__main__":
    main()
