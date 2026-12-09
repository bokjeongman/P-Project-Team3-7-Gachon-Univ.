"""B0–B2 DEM detection without changes to the preprocessing pipeline."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.ndimage import vectorized_filter


@dataclass(frozen=True)
class Config:
    method: str
    slope: float
    deviation_m: float = 25.0
    k: float = 3.0
    window: int = 5
    min_neighbors: int = 8
    mad_floor_m: float = 1.0


def neighborhood(z, window, min_neighbors, *, mad=False):
    footprint = np.ones((window, window), dtype=bool)
    footprint[window // 2, window // 2] = False

    def statistics(values, *, axis):
        median = np.nanmedian(values, axis=axis, keepdims=True)
        enough = np.count_nonzero(np.isfinite(values), axis=axis) >= min_neighbors
        statistic = (
            np.nanmedian(np.abs(values - median), axis=axis)
            if mad else np.squeeze(median, axis=axis)
        )
        return np.where(enough, statistic, np.nan)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        return vectorized_filter(
            z, statistics, footprint=footprint, mode="constant", cval=np.nan,
            batch_memory=32 * 1024**2,
        )


def local_deviation(z, window=5, min_neighbors=8):
    return np.abs(z - neighborhood(z, window, min_neighbors))


def compute_features(dem, valid, config, resolution, msa):
    z = np.where(valid & np.isfinite(dem), dem, np.nan).astype(np.float32)
    features = {"slope": msa(z, valid, resolution)}
    if config.method != "B0":
        deviation = local_deviation(z, config.window, config.min_neighbors)
        features["deviation"] = deviation
        if config.method == "B2":
            features["median"] = neighborhood(deviation, config.window, config.min_neighbors)
            features["mad"] = neighborhood(deviation, config.window, config.min_neighbors, mad=True)
    return features


def anomaly_score(features, valid, config):
    slope_ratio = features["slope"] / config.slope
    if config.method == "B0":
        return features["slope"]

    threshold = config.deviation_m
    if config.method == "B2":
        spread = 1.4826 * np.maximum(features["mad"], config.mad_floor_m)
        threshold = np.fmax(threshold, features["median"] + config.k * spread)

    # Units cancel before combining the two detection paths.
    score = np.fmax(slope_ratio, features["deviation"] / threshold)
    return np.where(valid, score, np.nan)


def predict_features(features, valid, config):
    score = anomaly_score(features, valid, config)
    threshold = config.slope if config.method == "B0" else 1.0
    return score, (valid & np.isfinite(score) & (score >= threshold)).astype(np.uint8)


def baseline_predict(dem, valid_mask, params):
    """Notebook-compatible interface: DEM in meters, bool mask, params -> score, pred."""
    from baseline_upgrade.compat import original_msa

    dem, valid = np.asarray(dem), np.asarray(valid_mask, dtype=bool)
    if dem.ndim != 2 or dem.shape != valid.shape:
        raise ValueError("Expected matching two-dimensional DEM and mask")
    config = Config(
        params.get("method", "B0"), params["threshold"], params.get("deviation_m", 25.0),
        params.get("k", 3.0), params.get("window", 5), params.get("min_neighbors", 8),
        params.get("mad_floor_m", 1.0),
    )
    if (config.method not in {"B0", "B1", "B2"}
            or not all(np.isfinite(x) and x > 0 for x in
                       (config.slope, config.deviation_m, config.mad_floor_m))
            or not np.isfinite(config.k) or config.k < 0
            or config.window < 3 or config.window % 2 == 0
            or not 1 <= config.min_neighbors < config.window**2):
        raise ValueError("Invalid baseline configuration")
    resolution = params.get("resolution", (90.0, 90.0))
    valid = valid & np.isfinite(dem)
    features = compute_features(dem, valid, config, resolution, original_msa())
    return predict_features(features, valid, config)
