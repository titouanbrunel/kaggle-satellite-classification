import numpy as np
import pandas as pd
import geopandas as gpd

from .config import URBAN_DENSITY_MAP


class FeatureEngineer:
    """Builds all features from raw GeoJSON data."""

    def transform(self, df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        df = self._cleanup_geometry(df)
        df = self._add_geometric_features(df)
        df = self._add_color_features(df)
        df = self._add_urban_density(df)
        df = self._preprocess_dates(df)
        df = self._add_status_change_features(df)
        return df

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def _cleanup_geometry(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        if df.crs is None or df.crs.is_geographic:
            df = df.to_crs(epsg=3857)
        df["geometry"] = df["geometry"].buffer(0)
        return df

    @staticmethod
    def _add_geometric_features(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        df["area"] = df.geometry.area.fillna(0)
        df["perimeter"] = df.geometry.length.fillna(0)
        df["compactness"] = np.where(
            df["perimeter"] > 0,
            4 * np.pi * df["area"] / (df["perimeter"] ** 2),
            0,
        )

        bounds = df.geometry.bounds
        df["bounds_area"] = (bounds.maxx - bounds.minx) * (bounds.maxy - bounds.miny)
        df["bounds_ratio"] = np.where(
            df["bounds_area"] > 0, df["area"] / df["bounds_area"], 0
        )

        centroids = df.geometry.centroid
        df["centroid_x"] = centroids.x.fillna(0)
        df["centroid_y"] = centroids.y.fillna(0)
        return df

    # -------------------------------------------------------------------- color
    @staticmethod
    def _add_color_features(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        variability_cols = []
        for i in range(1, 6):
            rgb_cols = [
                f"img_red_mean_date{i}",
                f"img_green_mean_date{i}",
                f"img_blue_mean_date{i}",
            ]
            df[f"color_mean_date{i}"] = df[rgb_cols].mean(axis=1)

        for i in range(1, 5):
            col = f"color_diff_{i}_{i + 1}"
            df[col] = abs(df[f"color_mean_date{i}"] - df[f"color_mean_date{i + 1}"])
            variability_cols.append(col)

        df["color_variability"] = df[variability_cols].mean(axis=1)
        return df

    # -------------------------------------------------------------- urban density
    @staticmethod
    def _add_urban_density(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        df["urban_density_index"] = df["urban_type"].map(URBAN_DENSITY_MAP).fillna(1)
        return df

    # -------------------------------------------------------------------- dates
    @staticmethod
    def _preprocess_dates(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        for i in range(1, 6):
            date_col = f"date{i}"
            if date_col not in df.columns:
                continue
            df[date_col] = pd.to_datetime(df[date_col], format="%d-%m-%Y")
            df[f"{date_col}_month"] = df[date_col].dt.month
            df[f"{date_col}_year"] = df[date_col].dt.year
            if i > 1:
                prev = f"date{i - 1}"
                df[f"days_between_{i - 1}_{i}"] = (
                    (df[date_col] - df[prev]).dt.days.fillna(0)
                )

        for i in range(1, 6):
            col = f"change_status_date{i}"
            if col in df.columns:
                df[f"{col}_encoded"] = pd.factorize(df[col])[0]
        return df

    # ---------------------------------------------------------- status changes
    @staticmethod
    def _add_status_change_features(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        status_cols = [
            c
            for c in df.columns
            if c.startswith("change_status_date") and not c.endswith("encoded")
        ]
        if not status_cols:
            return df

        df["unique_status_count"] = df[status_cols].nunique(axis=1)

        df["status_transitions"] = 0
        for i in range(len(status_cols) - 1):
            df["status_transitions"] += (
                df[status_cols[i]] != df[status_cols[i + 1]]
            ).astype(int)

        date_cols = sorted(
            [
                c
                for c in df.columns
                if c.startswith("date") and c.replace("date", "").isdigit()
            ]
        )
        if not date_cols:
            return df

        dates = pd.DataFrame(
            {c: pd.to_datetime(df[c], format="%d-%m-%Y", errors="coerce") for c in date_cols}
        )
        df["total_duration"] = (dates[date_cols[-1]] - dates[date_cols[0]]).dt.days

        unique_statuses = set()
        for col in status_cols:
            unique_statuses.update(df[col].dropna().unique())

        for status in unique_statuses:
            if not isinstance(status, str):
                continue
            key = status.replace(" ", "_").lower()
            dur_key = f"duration_{key}"
            df[dur_key] = 0

            for i in range(len(date_cols) - 1):
                scol = f"change_status_date{i}"
                if scol not in df.columns:
                    continue
                mask = df[scol] == status
                if mask.any():
                    duration = (dates[date_cols[i + 1]] - dates[date_cols[i]]).dt.days
                    df.loc[mask, dur_key] += duration.where(mask, 0)

            df[f"ratio_{key}"] = df[dur_key] / df["total_duration"].replace(0, 1)

        return df
