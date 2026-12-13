import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ndcg, query_interval
from models import ITERATIONS, SEEDS, forecast, read_searches
from relevance import TEXT_FEATURES


def query_ids(path):
    frame = pd.read_csv(path, usecols=["search_id", "query"], dtype={"search_id": str})
    queries = frame.groupby("search_id", sort=False)["query"].first()
    normalized = queries.fillna("").str.lower().str.strip()
    return pd.Series(pd.factorize(normalized)[0], index=queries.index)


def original_features(data):
    return replace(data, features=data.features.drop(columns=TEXT_FEATURES))


def evaluate_day(directory, queries, day):
    train = read_searches(directory, list(range(day - 1)), training=True)
    valid = read_searches(directory, [day])
    active = np.maximum.reduceat(valid.target, np.cumsum(valid.sizes) - valid.sizes) > 0
    table = queries.loc[valid.ids[active]].to_frame("query")
    table["seen"] = table["query"].isin(queries.loc[train.ids])
    table["day"] = day

    def evaluate(scores):
        if not np.isfinite(scores).all():
            raise ValueError("Invalid prediction")
        return ndcg(valid.target, scores, valid.sizes)

    for name in ("text", "base"):
        if name == "base":
            train, valid = original_features(train), original_features(valid)
        predictions = []
        for seed in SEEDS:
            scores = forecast(ITERATIONS, train, valid, seed)
            predictions.append(scores)
            table[f"{name}_{seed}"] = evaluate(scores)
            print(day, name, seed, table[f"{name}_{seed}"].mean(), flush=True)
        table[name] = evaluate(np.mean(predictions, axis=0))
    return table


def summarize(table):
    change = table["text"] - table["base_42"]
    text_gain = table["text"] - table["base"]
    queries = table["query"].to_numpy()
    return {
        "searches": len(table),
        "unique_queries": int(table["query"].nunique()),
        "v1": table["base_42"].mean(),
        "v2": table["text"].mean(),
        "change": change.mean(),
        "change_query_95": query_interval(change, queries),
        "original_features_three_seeds": table["base"].mean(),
        "text_gain": text_gain.mean(),
        "text_gain_query_95": query_interval(text_gain, queries),
        "gain_by_seed": {
            str(seed): (table[f"text_{seed}"] - table[f"base_{seed}"]).mean()
            for seed in SEEDS
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/v2"))
    args = parser.parse_args()
    queries = query_ids(args.data / "train.csv.gz")
    folds = [
        evaluate_day(args.cache / "train", queries, day)
        for day in (2, 3, 4)
    ]
    table = pd.concat(folds, verify_integrity=True)
    report = {
        "days": {str(day): summarize(rows) for day, rows in table.groupby("day")},
        "all": summarize(table),
        "unseen_queries": summarize(table.loc[~table["seen"]]),
        "seen_queries": summarize(table.loc[table["seen"]]),
    }
    output = args.cache / "comparison.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output, report["all"])


if __name__ == "__main__":
    main()
