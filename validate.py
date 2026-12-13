import argparse
import json
from pathlib import Path

import numpy as np

from metrics import ndcg, paired_interval
from models import fit_model, forecast, predict, read_searches, standardize


CHECKPOINTS = {"lambdarank": [50, 100, 200], "catboost": [100, 200, 400]}


def evaluate(data, scores):
    if not np.isfinite(scores).all():
        raise ValueError("Invalid prediction")
    return ndcg(data.target, scores, data.sizes)


def choose_iteration(candidates):
    best = max(candidates, key=lambda step: candidates[step][1].mean())
    reference = candidates[best][1]
    for step in sorted(candidates):
        difference = reference - candidates[step][1]
        standard_error = difference.std(ddof=1) / np.sqrt(len(difference))
        if difference.mean() <= standard_error:
            return step
    return best


def choose_model(directory):
    train = read_searches(directory, [0], training=True)
    valid = read_searches(directory, [2])
    baseline = evaluate(valid, valid.pctr)
    print("pctr", baseline.mean(), "active searches", len(baseline))
    results = {"pctr": float(baseline.mean())}
    configurations = {"pctr": {}}
    predictions = {}
    for name, checkpoints in CHECKPOINTS.items():
        model = fit_model(name, train, max(checkpoints))
        candidates = {}
        for step in checkpoints:
            scores = predict(model, valid, step)
            values = evaluate(valid, scores)
            label = f"{name}_{step}"
            results[label] = float(values.mean())
            print(label, results[label])
            candidates[step] = (scores, values)
        step = choose_iteration(candidates)
        scores, values = candidates[step]
        predictions[name] = standardize(scores, valid.sizes)
        configurations[name] = {name: step}
        results[name] = float(values.mean())
    blend = np.mean(list(predictions.values()), axis=0)
    results["blend"] = float(evaluate(valid, blend).mean())
    configurations["blend"] = configurations["catboost"] | configurations["lambdarank"]
    winner = max(configurations, key=results.get)
    selection = configurations[winner]
    print("blend", results["blend"], "selected", winner, selection)
    return {
        "validation": results,
        "active_searches": len(baseline),
        "configurations": configurations,
        "selected": selection,
    }


def holdout(directory, selection):
    train = read_searches(directory, [0, 1, 2], training=True)
    check = read_searches(directory, [4])
    baseline = evaluate(check, check.pctr)
    scores = forecast(selection, train, check)
    values = evaluate(check, scores)
    return {
        "active_searches": len(values),
        "pctr": float(baseline.mean()),
        "model": float(values.mean()),
        "difference": float((values - baseline).mean()),
        "interval_95": paired_interval(baseline, values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "check"])
    parser.add_argument("--cache", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    directory = args.cache / "train"
    plan = args.cache / "selection.json"
    if args.stage == "select":
        report = choose_model(directory)
        output = plan
    else:
        selection = json.loads(plan.read_text(encoding="utf-8"))["selected"]
        report = holdout(directory, selection)
        output = args.cache / "holdout.json"
        print(report)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
