"""
Analyze a clean US-only ESCI split plan.

The script does not write train/validation/test parquet files. It only reports:
  - original US train/test sizes
  - proposed train/validation sizes when splitting original train by query_id
  - full-test and Vespa-comparable test-small-1 sizes
  - label and candidate-list summaries that matter for comparing scores
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_EXAMPLES_PATH = "../bachelorproject(OLD)/shopping_queries_dataset_examples.parquet"
LABEL_ORDER = ("E", "Exact", "S", "Substitute", "C", "Complement", "I", "Irrelevant")


def pct(part: int | float, whole: int | float) -> float:
    return 0.0 if whole == 0 else 100.0 * float(part) / float(whole)


def fmt_pct(part: int | float, whole: int | float) -> str:
    return f"{pct(part, whole):5.2f}%"


def candidate_stats(df: pd.DataFrame) -> dict[str, Any]:
    sizes = df.groupby("query_id", sort=False).size()
    if sizes.empty:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0}
    return {
        "mean": float(sizes.mean()),
        "median": float(sizes.median()),
        "p95": float(sizes.quantile(0.95)),
        "max": int(sizes.max()),
    }


def label_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = df["esci_label"].fillna("MISSING").astype(str).value_counts().to_dict()
    ordered = {label: int(counts[label]) for label in LABEL_ORDER if label in counts}
    ordered.update({str(k): int(v) for k, v in sorted(counts.items()) if k not in ordered})
    return ordered


def scope_stats(df: pd.DataFrame, total_rows: int, total_queries: int) -> dict[str, Any]:
    n_rows = int(len(df))
    n_queries = int(df["query_id"].nunique())
    return {
        "rows": n_rows,
        "queries": n_queries,
        "products": int(df["product_id"].nunique()),
        "row_pct_of_all_us": pct(n_rows, total_rows),
        "query_pct_of_all_us": pct(n_queries, total_queries),
        "labels": label_counts(df),
        "candidates_per_query": candidate_stats(df),
    }


def print_scope(name: str, stats: dict[str, Any], total_rows: int, total_queries: int) -> None:
    cands = stats["candidates_per_query"]
    print(f"{name:<24} rows={stats['rows']:>8,d} ({fmt_pct(stats['rows'], total_rows)})  "
          f"queries={stats['queries']:>7,d} ({fmt_pct(stats['queries'], total_queries)})  "
          f"products={stats['products']:>8,d}")
    print(f"{'':<24} candidates/query: mean={cands['mean']:.2f}, "
          f"median={cands['median']:.0f}, p95={cands['p95']:.0f}, max={cands['max']}")


def print_labels(name: str, counts: dict[str, int], total: int) -> None:
    parts = [f"{label}={count:,} ({fmt_pct(count, total)})" for label, count in counts.items()]
    print(f"{name:<24} " + "; ".join(parts))


def split_train_queries(train_df: pd.DataFrame, val_frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    qids = train_df["query_id"].drop_duplicates().to_numpy().copy()
    rng = np.random.RandomState(seed)
    rng.shuffle(qids)
    n_val = int(round(len(qids) * val_frac))
    val_qids = set(qids[:n_val])
    is_val = train_df["query_id"].isin(val_qids)
    return train_df.loc[~is_val].copy(), train_df.loc[is_val].copy()


def validation_fraction_table(train_df: pd.DataFrame, total_queries: int, fractions: list[float], seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for frac in fractions:
        proposed_train, proposed_val = split_train_queries(train_df, frac, seed)
        rows.append(
            {
                "validation_fraction_of_original_train_queries": frac,
                "train_queries": int(proposed_train["query_id"].nunique()),
                "validation_queries": int(proposed_val["query_id"].nunique()),
                "validation_pct_of_all_us_queries": pct(proposed_val["query_id"].nunique(), total_queries),
                "train_rows": int(len(proposed_train)),
                "validation_rows": int(len(proposed_val)),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--examples-path", default=DEFAULT_EXAMPLES_PATH)
    parser.add_argument("--locale", default="us")
    parser.add_argument("--validation-frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 < args.validation_frac < 1.0):
        raise ValueError("--validation-frac must be between 0 and 1")
    if not os.path.exists(args.examples_path):
        raise FileNotFoundError(f"Examples parquet not found: {args.examples_path}")

    cols = ["split", "product_locale", "small_version", "query_id", "product_id", "esci_label"]
    df = pd.read_parquet(args.examples_path, columns=cols)
    us = df[df["product_locale"] == args.locale].copy()
    train_original = us[us["split"] == "train"].copy()
    test_full = us[us["split"] == "test"].copy()
    test_small1 = test_full[test_full["small_version"] == 1].copy()

    total_rows = int(len(us))
    total_queries = int(us["query_id"].nunique())
    proposed_train, proposed_val = split_train_queries(train_original, args.validation_frac, args.seed)

    scopes = {
        "all_us": scope_stats(us, total_rows, total_queries),
        "original_train": scope_stats(train_original, total_rows, total_queries),
        "proposed_train": scope_stats(proposed_train, total_rows, total_queries),
        "proposed_validation": scope_stats(proposed_val, total_rows, total_queries),
        "test_full": scope_stats(test_full, total_rows, total_queries),
        "test_small1_vespa": scope_stats(test_small1, total_rows, total_queries),
    }

    overlap_train_test = sorted(
        int(qid)
        for qid in (set(train_original["query_id"].unique()) & set(test_full["query_id"].unique()))
    )
    small_breakdown = (
        us.groupby(["split", "small_version"])
        .agg(rows=("product_id", "size"), queries=("query_id", "nunique"), products=("product_id", "nunique"))
        .reset_index()
        .to_dict(orient="records")
    )
    val_options = validation_fraction_table(
        train_original,
        total_queries,
        fractions=[0.05, 0.10, 0.15, 0.20],
        seed=args.seed,
    )

    print("\nESCI US split planning analysis")
    print("=" * 88)
    print(f"examples parquet : {args.examples_path}")
    print(f"locale           : {args.locale}")
    print(f"validation frac  : {args.validation_frac:.0%} of original train queries")
    print(f"split seed       : {args.seed}")
    print()

    print("Scopes")
    print("-" * 88)
    for name in ("all_us", "original_train", "proposed_train", "proposed_validation", "test_full", "test_small1_vespa"):
        print_scope(name, scopes[name], total_rows, total_queries)
    print()

    print("Final-test proportions")
    print("-" * 88)
    print(f"test_full queries        : {scopes['test_full']['queries']:,} / {total_queries:,} "
          f"({fmt_pct(scopes['test_full']['queries'], total_queries)} of all US queries)")
    print(f"test_small1_vespa queries: {scopes['test_small1_vespa']['queries']:,} / {total_queries:,} "
          f"({fmt_pct(scopes['test_small1_vespa']['queries'], total_queries)} of all US queries)")
    print(f"test_small1_vespa within full test: {scopes['test_small1_vespa']['queries']:,} / "
          f"{scopes['test_full']['queries']:,} "
          f"({fmt_pct(scopes['test_small1_vespa']['queries'], scopes['test_full']['queries'])} of test queries)")
    print()

    print("Validation-size options")
    print("-" * 88)
    for row in val_options:
        print(
            f"val={row['validation_fraction_of_original_train_queries']:.0%}: "
            f"train_q={row['train_queries']:>6,d}, val_q={row['validation_queries']:>6,d} "
            f"({row['validation_pct_of_all_us_queries']:5.2f}% of all US queries), "
            f"train_rows={row['train_rows']:>9,d}, val_rows={row['validation_rows']:>8,d}"
        )
    print()

    print("Label distributions")
    print("-" * 88)
    for name in ("original_train", "proposed_validation", "test_full", "test_small1_vespa"):
        print_labels(name, scopes[name]["labels"], scopes[name]["rows"])
    print()

    print("small_version breakdown")
    print("-" * 88)
    for row in small_breakdown:
        print(
            f"split={row['split']:<5} small_version={row['small_version']}: "
            f"rows={row['rows']:>8,d}, queries={row['queries']:>7,d}, products={row['products']:>8,d}"
        )
    print()

    print("Leakage check")
    print("-" * 88)
    print(f"query_id overlap between original train and full test: {len(overlap_train_test):,}")
    if overlap_train_test:
        overlap_train_rows = int(train_original["query_id"].isin(overlap_train_test).sum())
        overlap_test_rows = int(test_full["query_id"].isin(overlap_train_test).sum())
        print(f"overlapping query_ids: {overlap_train_test[:10]}")
        print(
            "strict no-query-overlap option: drop these from train/validation pool "
            f"({overlap_train_rows:,} train rows; {overlap_test_rows:,} test rows share the ID)"
        )
    print("Recommended final setup: choose pipelines on proposed_validation, train on proposed_train "
          "or train+validation, then report both test_full and test_small1_vespa.")
    print("=" * 88)

    if args.out_json:
        payload = {
            "examples_path": args.examples_path,
            "locale": args.locale,
            "validation_fraction": args.validation_frac,
            "seed": args.seed,
            "scopes": scopes,
            "test_small1_query_pct_of_all_us": scopes["test_small1_vespa"]["query_pct_of_all_us"],
            "test_full_query_pct_of_all_us": scopes["test_full"]["query_pct_of_all_us"],
            "test_small1_query_pct_of_full_test": pct(scopes["test_small1_vespa"]["queries"], scopes["test_full"]["queries"]),
            "validation_size_options": val_options,
            "small_version_breakdown": small_breakdown,
            "train_test_query_overlap": len(overlap_train_test),
            "overlap_query_ids": overlap_train_test,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved JSON summary -> {args.out_json}")


if __name__ == "__main__":
    main()
