#!/usr/bin/env python3
"""
Compare a metrics.json written by the evaluation container with
test_evaluations/output/expected_metrics.json, ignoring the order of the
per-case results.

Usage:
    python3 compare_docker_metrics.py <actual metrics.json> <expected_metrics.json>

Exits 0 if they match; otherwise prints a diff and exits 1. They match only if
their JSON is the same apart from key order and the order of the cases, so 1,
1.0 and true all differ.
"""

import argparse
import difflib
import json
import sys


def normalize(metrics):
    """The metrics with the per-case results sorted by case id."""
    if not isinstance(metrics, dict):
        raise ValueError("expected a JSON object")
    if "results" not in metrics:
        return metrics
    return dict(metrics, results=sorted(metrics["results"], key=case_id))


def case_id(result):
    return str(result.get("case_id", "")) if isinstance(result, dict) else ""


def format_json(data):
    """Deterministic, line-oriented JSON for diffing."""
    return json.dumps(data, indent=2, sort_keys=True).splitlines(keepends=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", help="path to the generated metrics.json")
    parser.add_argument("expected", help="path to expected_metrics.json")
    args = parser.parse_args(argv)

    metrics = {}
    for name in ("actual", "expected"):
        path = getattr(args, name)
        with open(path, encoding="utf-8") as f:
            try:
                metrics[name] = normalize(json.load(f))
            except ValueError as error:
                print(f"=+= [MISMATCH] {path} is not a metrics.json: {error}")
                return 1

    # The container publishes no "results"; if it ever does, keep the mismatch
    if "results" not in metrics["actual"]:
        metrics["expected"].pop("results", None)
    metrics = {name: format_json(data) for name, data in metrics.items()}

    if metrics["actual"] == metrics["expected"]:
        print("=+= [PASS] metrics.json matches expected_metrics.json")
        return 0

    print("=+= [MISMATCH] between metrics.json and expected_metrics.json\n")
    diff = difflib.unified_diff(
        metrics["expected"],
        metrics["actual"],
        fromfile=args.expected,
        tofile=args.actual,
    )
    print("".join(diff))
    return 1


if __name__ == "__main__":
    sys.exit(main())
