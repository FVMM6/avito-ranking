import re
from functools import lru_cache

import numpy as np
import pandas as pd


@lru_cache(maxsize=50_000)
def tokens(text):
    return re.findall(r"[a-zа-я]+|\d+", text.lower().replace("ё", "е"))


def text_similarity(query, title):
    words = tokens(query)
    terms = tokens(title)
    requested = set(words)
    offered = set(terms)
    digits = {word for word in requested if word.isdigit()}
    overlap = len(requested & offered)
    prefixes = {word[:4] for word in requested}
    matched = prefixes & {word[:4] for word in offered}
    return (
        len(words),
        len(terms),
        len(title),
        overlap / max(len(requested), 1),
        overlap / max(len(offered), 1),
        len(matched) / max(len(prefixes), 1),
        len(digits - offered),
        int(bool(words) and words[0] in offered),
        int(bool(words) and " ".join(words) in " ".join(terms)),
    )


def text_features(frame):
    names = [
        "query_words", "title_words", "title_length", "coverage", "precision",
        "prefix_coverage", "missing_numbers", "first_word", "phrase_match",
    ]
    pairs = zip(frame["query"].fillna(""), frame["title"].fillna(""))
    rows = [text_similarity(query, title) for query, title in pairs]
    values = np.asarray(rows, dtype=np.float32)
    return pd.DataFrame(values, columns=names, index=frame.index)


def make_features(frame):
    group = frame["search_id"]
    excluded = ["search_id", "item_id", "day", "query", "title", "target", "location_id"]
    features = frame.drop(columns=excluded, errors="ignore").astype("float32")
    features = pd.concat([features, text_features(frame)], axis=1)
    features["log_price"] = np.log1p(frame["price"].clip(lower=0))
    locations = frame.groupby(["search_id", "location_id"], sort=False)
    prices = frame.groupby(["search_id", "price"], sort=False)
    features["location_count"] = locations["price"].transform("size")
    features["same_price"] = prices["price"].transform("size")
    features["price_distance"] = frame["price_vs_user_logcat_median_7d"].abs()
    features["search_size"] = group.groupby(group, sort=False).transform("size")
    relative_features = [
        "pctr", "log_price", "item_age_days", "coverage",
        "prefix_coverage", "price_distance", "title_length", "location_count",
    ]
    for name in relative_features:
        values = features[name]
        grouped = values.groupby(group, sort=False)
        features[f"{name}_rank"] = grouped.rank(method="average", pct=True)
        features[f"{name}_delta"] = values - grouped.transform("median")
    probability = features["pctr"].groupby(group, sort=False)
    features["pctr_gap"] = probability.transform("max") - features["pctr"]
    features["pctr_std"] = probability.transform("std")
    centered = features["pctr"] - probability.transform("mean")
    features["pctr_z"] = centered / (features["pctr_std"] + 1e-6)
    features["price_deviation"] = features["log_price_delta"].abs()
    return features.astype("float32")
