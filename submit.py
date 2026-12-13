import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from models import forecast, read_searches
from prepare import KEYS


def align_scores(directory, sample, scores):
    keys = pl.read_parquet(sorted(directory.glob("*.parquet")), columns=KEYS)
    predictions = keys.with_columns(pl.Series("score", scores))
    template = pl.read_csv(sample, columns=KEYS)
    answer = template.join(predictions, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if len(answer) != len(predictions) or not np.isfinite(answer["score"].to_numpy()).all():
        raise ValueError("Prediction keys or scores do not match the template")
    return answer.select("search_id", "item_id", "score")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("submissions/submission.csv"))
    args = parser.parse_args()
    plan = json.loads((args.cache / "selection.json").read_text(encoding="utf-8"))
    train = read_searches(args.cache / "train", training=True)
    test = read_searches(args.cache / "test")
    print("Training rows:", len(train.features), "Test rows:", len(test.features))
    scores = forecast(plan["selected"], train, test)
    answer = align_scores(args.cache / "test", args.data / "sample_submission.csv", scores)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(".csv.tmp")
    answer.write_csv(temporary)
    temporary.replace(args.output)
    print(args.output, len(answer))


if __name__ == "__main__":
    main()
