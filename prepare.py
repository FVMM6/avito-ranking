import argparse
from pathlib import Path

import pandas as pd
import polars as pl

from features import make_features
from relevance import relevance_features


KEYS = ["search_id", "item_id"]


def complete_searches(path):
    tail = pd.DataFrame()
    for chunk in pd.read_csv(path, chunksize=120_000, dtype=dict.fromkeys(KEYS, "str")):
        frame = pd.concat([tail, chunk], ignore_index=True)
        if not frame["search_id"].is_monotonic_increasing:
            raise ValueError("Expected the original files sorted by search_id")
        last = frame["search_id"].iat[-1]
        cut = frame["search_id"].searchsorted(last)
        tail = frame.iloc[cut:].copy()
        if cut:
            yield frame.iloc[:cut]
    if len(tail):
        yield tail


def prepare(path, destination, seen):
    destination.mkdir(parents=True, exist_ok=True)
    total = 0
    for part, frame in enumerate(complete_searches(path)):
        if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
            raise ValueError("Invalid search and item keys")
        days = frame.groupby("search_id", sort=False)["day"].nunique()
        if not days.eq(1).all() or seen.intersection(days.index):
            raise ValueError("Each search must belong to one day and one split")
        seen.update(days.index)
        frame = frame.sort_values(KEYS).reset_index(drop=True)
        features = pd.concat(
            [make_features(frame), relevance_features(frame)],
            axis=1,
        ).astype("float32")
        features["pctr"] = frame["pctr"]
        features["day"] = frame["day"].astype("int8")
        if "target" in frame:
            if not frame["target"].isin([0, 1, 3]).all():
                raise ValueError("Unexpected target")
            features["target"] = frame["target"].astype("int8")
        table = pl.DataFrame({name: column.to_numpy() for name, column in features.items()})
        table = table.with_columns([pl.Series(key, frame[key].tolist()) for key in KEYS])
        table.write_parquet(destination / f"{part:03d}.parquet")
        total += len(frame)
        print(path.name, total, flush=True)
    (destination / "complete").write_text(str(total), encoding="ascii")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/v2"))
    args = parser.parse_args()
    seen = set()
    for name in ["train", "test"]:
        destination = args.cache / name
        if destination.exists():
            raise FileExistsError(f"Choose a fresh --cache directory: {destination}")
        prepare(args.data / f"{name}.csv.gz", destination, seen)


if __name__ == "__main__":
    main()
