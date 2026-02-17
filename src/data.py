import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.preprocessing import StandardScaler

from .config import CHANGE_TYPE_MAP, EXCLUDED_COLUMNS, EXCLUDED_PREFIXES
from .features import FeatureEngineer


class DataPipeline:
    """Loads raw GeoJSON, engineers features, encodes categoricals, and scales."""

    def __init__(self):
        self.feature_engineer = FeatureEngineer()
        self.scaler = StandardScaler()
        self.feature_columns: list[str] = []

    # ----------------------------------------------------------------- public API
    def load_and_process(
        self, train_path: str, test_path: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Index]:
        """Returns (X_train_scaled, y_train, X_test_scaled, test_ids)."""
        train_df = gpd.read_file(train_path)
        test_df = gpd.read_file(test_path)

        train_df = self.feature_engineer.transform(train_df)
        test_df = self.feature_engineer.transform(test_df)

        train_df = self._encode_categoricals(train_df)
        self.feature_columns = self._select_feature_columns(train_df)

        test_df = self._encode_categoricals(test_df, ref_columns=self.feature_columns)

        X_train = self._clean_numerics(train_df[self.feature_columns].copy())
        X_test = self._clean_numerics(test_df[self.feature_columns].copy())

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        X_train_scaled = np.nan_to_num(X_train_scaled)
        X_test_scaled = np.nan_to_num(X_test_scaled)

        y_train = train_df["change_type"].map(CHANGE_TYPE_MAP)

        return X_train_scaled, y_train, X_test_scaled, test_df.index

    # ------------------------------------------------------------ categoricals
    @staticmethod
    def _encode_categoricals(
        df: gpd.GeoDataFrame, ref_columns: list[str] | None = None
    ) -> gpd.GeoDataFrame:
        df = df.copy()

        if "urban_type" in df.columns:
            urban_dummies = pd.get_dummies(df["urban_type"], prefix="urban")
            df = pd.concat([df, urban_dummies], axis=1)

        if "geography_type" in df.columns:
            geo_dummies = pd.get_dummies(df["geography_type"], prefix="geo")
            df = pd.concat([df, geo_dummies], axis=1)

        if ref_columns is not None:
            for col in ref_columns:
                if col not in df.columns:
                    df[col] = 0
            df = df[ref_columns]

        return df

    # ------------------------------------------------------------- column selection
    @staticmethod
    def _select_feature_columns(df: gpd.GeoDataFrame) -> list[str]:
        return [
            col
            for col in df.columns
            if col not in EXCLUDED_COLUMNS
            and not any(col.startswith(p) for p in EXCLUDED_PREFIXES)
        ]

    @staticmethod
    def _clean_numerics(df: pd.DataFrame) -> pd.DataFrame:
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(df.mean())
        return df
