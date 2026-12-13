from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier

from metrics import dcg


ITERATIONS = {"catboost": 100, "lambdarank": 50}
SEEDS = (42, 17, 93)


@dataclass
class Searches:
    features: pd.DataFrame
    sizes: np.ndarray
    target: np.ndarray | None
    ids: np.ndarray

    @property
    def pctr(self):
        return self.features["pctr"].to_numpy()


def read_searches(directory, days=None, training=False):
    if not (directory / "complete").is_file():
        raise ValueError(f"Incomplete feature cache: {directory}")
    rows = pl.scan_parquet(sorted(directory.glob("*.parquet")))
    if days is not None:
        rows = rows.filter(pl.col("day").is_in(days))
    if training:
        rows = rows.filter(pl.col("target").max().over("search_id") > 0)
    frame = rows.drop("item_id", "day").collect()
    runs = frame["search_id"].rle()
    groups = runs.struct.field("len").to_numpy()
    ids = runs.struct.field("value").to_numpy()
    labels = frame["target"].to_numpy() if "target" in frame else None
    names = [name for name in frame.columns if name not in {"search_id", "target"}]
    features = pd.DataFrame({name: frame[name].to_numpy() for name in names}, copy=False)
    features["category"] = features["category"].astype("int32")
    return Searches(features, groups.astype(int), labels, ids)


def fit_model(name, train, iterations, seed=42):
    if name == "lambdarank":
        data = lgb.Dataset(
            train.features,
            label=train.target,
            group=train.sizes,
            categorical_feature=["category"],
        )
        params = {
            "objective": "lambdarank",
            "label_gain": [0, 1, 2, 3],
            "lambdarank_truncation_level": 13,
            "learning_rate": 0.045,
            "num_leaves": 15,
            "min_data_in_leaf": 300,
            "lambda_l2": 8,
            "feature_fraction": 0.85,
            "num_threads": 4,
            "seed": seed,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        }
        return lgb.train(params, data, num_boost_round=iterations)
    if name == "catboost":
        ideal = dcg(train.target, train.target, train.sizes)
        relevance = train.target / np.repeat(ideal, train.sizes)
        model = CatBoostClassifier(
            loss_function="CrossEntropy",
            iterations=iterations,
            learning_rate=0.07,
            depth=6,
            l2_leaf_reg=6,
            one_hot_max_size=50,
            cat_features=["category"],
            random_seed=seed,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        )
        return model.fit(train.features, relevance)
    raise ValueError(name)


def predict(model, data, iterations):
    if isinstance(model, lgb.Booster):
        return model.predict(data.features, num_iteration=iterations, num_threads=4)
    return model.predict(
        data.features, prediction_type="RawFormulaVal", ntree_end=iterations, thread_count=4
    )


def standardize(scores, sizes):
    starts = np.cumsum(sizes) - sizes
    means = np.add.reduceat(scores, starts) / sizes
    centered = scores - np.repeat(means, sizes)
    variance = np.add.reduceat(centered ** 2, starts) / sizes
    return centered / np.repeat(np.sqrt(variance) + 1e-8, sizes)


def forecast(selection, train, data, seed=42):
    if not selection:
        return data.pctr
    predictions = []
    for name, iterations in selection.items():
        model = fit_model(name, train, iterations, seed)
        scores = predict(model, data, iterations)
        predictions.append(standardize(scores, data.sizes))
    return np.mean(predictions, axis=0)


def ensemble(train, data):
    predictions = [forecast(ITERATIONS, train, data, seed) for seed in SEEDS]
    return np.mean(predictions, axis=0)
