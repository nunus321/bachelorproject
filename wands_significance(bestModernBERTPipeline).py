"""Query-level paired Student's t-test for the WANDS best-ModernBERT-pipeline run.

Reads per_query_metrics.csv from eval_wands_rerankers(bestModernBERTPipeline).py
and runs a paired t-test on per-query nDCG differences between ModernBERT,
BM25, Hybrid and Random. Reports mean difference, t-statistic and p-value.
Nothing is retrained or rescored.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


VARIANTS = ["WANDS_graded", "ESCI_strict"]
METRICS = ["nDCG@10", "nDCG@20", "nDCG@All"]
PRIMARY_VARIANT = "ESCI_strict"
PRIMARY_METRIC = "nDCG@All"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--per-query-metrics", required=True)
    p.add_argument("--out-dir", default="./runs/wands_significance_bestModernBERTPipeline")
    p.add_argument("--modernbert-system", default="modernbert_modernbert_pipeline_name_features")
    p.add_argument("--bm25-best-system", default="bm25_best_name_features")
    p.add_argument("--bm25-modernbert-pipeline-system", default="bm25_modernbert_pipeline_name_features")
    p.add_argument("--hybrid-system", default="hybrid_bm25_best_modernbert_best")
    p.add_argument("--random-system", default="random_mean")
    p.add_argument("--skip-random", action="store_true",
                   help="Skip the Random comparisons (useful if random_mean isn't in the input).")
    return p.parse_args()


# reshape the per_query_metrics CSV to long form

def load_long(csv_path: str) -> pd.DataFrame:
    """Return one row per (query_id, model, variant, metric, score).
    Accepts the wide format from the WANDS evaluators (columns like
    WANDS_graded_nDCG@10) or a long format with a gain_variant column."""
    df = pd.read_csv(csv_path)
    if "query_id" not in df.columns or "model" not in df.columns:
        sys.exit(f"Expected 'query_id' and 'model' columns. Got: {list(df.columns)}")

    if "gain_variant" in df.columns:
        keep = [c for c in METRICS if c in df.columns]
        if not keep:
            sys.exit(f"Long format has no nDCG@k columns. Columns: {list(df.columns)}")
        for c in keep:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        long = df[["query_id", "model", "gain_variant"] + keep].melt(
            id_vars=["query_id", "model", "gain_variant"],
            var_name="metric", value_name="score",
        )
        return long.rename(columns={"gain_variant": "variant"})

    parts = []
    for v in VARIANTS:
        for m in METRICS:
            col = f"{v}_{m}"
            if col in df.columns:
                parts.append(df[["query_id", "model"]].assign(
                    variant=v, metric=m, score=pd.to_numeric(df[col], errors="coerce")))
    if not parts:
        sys.exit(f"No '<variant>_nDCG@k' columns in input. Columns: {list(df.columns)}")
    return pd.concat(parts, ignore_index=True)


def check_input(long: pd.DataFrame) -> None:
    n_nan = int(long["score"].isna().sum())
    if n_nan:
        sys.exit(f"{n_nan} rows have NaN scores (probably non-numeric cells). Input file is likely wrong.")
    bad = long[(long.score < -1e-9) | (long.score > 1 + 1e-9)]
    if len(bad):
        sys.exit(f"nDCG scores out of [0, 1] in {len(bad)} rows. Input file is likely wrong.")
    dups = long.duplicated(["query_id", "model", "variant", "metric"]).sum()
    if dups:
        sys.exit(f"{dups} duplicate (query_id, model, variant, metric) rows in input.")


def compare_pair(a_series: pd.Series, b_series: pd.Series) -> Dict[str, float]:
    """Paired t-test on per-query scores aligned by query_id."""
    common = a_series.dropna().index.intersection(b_series.dropna().index)
    a = a_series.loc[common].to_numpy(dtype=float)
    b = b_series.loc[common].to_numpy(dtype=float)
    diff = a - b
    n = len(diff)

    if n < 2:
        sys.exit(f"Not enough paired queries ({n}) for paired tests.")

    t_stat, p_t = ttest_rel(a, b)

    return {
        "n_queries": n,
        "mean_A": float(np.mean(a)),
        "mean_B": float(np.mean(b)),
        "mean_diff": float(np.mean(diff)),
        "t_statistic": float(t_stat),
        "p_ttest": float(p_t),
    }


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    long = load_long(args.per_query_metrics)
    long = long[long.variant.isin(VARIANTS) & long.metric.isin(METRICS)].copy()
    check_input(long)

    present = set(long.model.unique())
    required = [
        ("modernbert", args.modernbert_system),
        ("bm25_best", args.bm25_best_system),
        ("bm25_modernbert_pipeline", args.bm25_modernbert_pipeline_system),
        ("hybrid", args.hybrid_system),
    ]
    if not args.skip_random:
        required.append(("random", args.random_system))
    for label, sys_name in required:
        if sys_name not in present:
            if label == "random":
                sys.exit(
                    "Random per-query scores are missing from the input CSV. "
                    "Pass --skip-random to run only the non-random comparisons.")
            sys.exit(f"System '{sys_name}' for {label} not found. "
                     f"Available models in input: {sorted(present)}")

    main_pairs: List[Tuple[str, str, str, str]] = [
        ("ModernBERT(best ModernBERT pipeline) vs BM25(best BM25 pipeline)",
         args.modernbert_system, args.bm25_best_system, "main"),
        ("Hybrid vs BM25(best BM25 pipeline)",
         args.hybrid_system, args.bm25_best_system, "main"),
        ("Hybrid vs ModernBERT(best ModernBERT pipeline)",
         args.hybrid_system, args.modernbert_system, "main"),
    ]

    random_pairs: List[Tuple[str, str, str, str]] = []
    if not args.skip_random:
        random_pairs = [
            ("ModernBERT(best ModernBERT pipeline) vs Random",
             args.modernbert_system, args.random_system, "random_sanity"),
            ("BM25(best BM25 pipeline) vs Random",
             args.bm25_best_system, args.random_system, "random_sanity"),
            ("Hybrid vs Random",
             args.hybrid_system, args.random_system, "random_sanity"),
        ]

    ablation_pairs: List[Tuple[str, str, str, str]] = [
        ("BM25(ModernBERT-selected pipeline) vs BM25(BM25-selected pipeline)",
         args.bm25_modernbert_pipeline_system, args.bm25_best_system, "bm25_pipeline_ablation")
    ]

    pairs = main_pairs + random_pairs + ablation_pairs
    if args.skip_random:
        print("Note: --skip-random was set; Random comparisons are not included.")

    results: List[Dict] = []

    for variant in VARIANTS:
        for metric in METRICS:
            cell = long[(long.variant == variant) & (long.metric == metric)]
            by_sys = cell.pivot_table(index="query_id", columns="model", values="score")
            for label, A, B, family in pairs:
                stats = compare_pair(by_sys[A], by_sys[B])
                results.append({
                    "variant": variant, "metric": metric, "comparison": label,
                    "system_A": A, "system_B": B, "family": family,
                    "primary": (variant == PRIMARY_VARIANT and metric == PRIMARY_METRIC
                                and family == "main"),
                    **stats,
                })

    col_order = [
        "variant", "metric", "comparison", "system_A", "system_B", "family", "primary",
        "n_queries", "mean_A", "mean_B", "mean_diff", "t_statistic", "p_ttest",
    ]
    df_results = pd.DataFrame(results)[col_order]
    df_results.to_csv(os.path.join(args.out_dir, "significance_results.csv"), index=False)

    primary_df = df_results[df_results.primary]
    primary_df.to_csv(os.path.join(args.out_dir, "primary_results.csv"), index=False)

    with open(os.path.join(args.out_dir, "significance_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "input_per_query_metrics": args.per_query_metrics,
            "systems": {
                "modernbert": args.modernbert_system,
                "bm25_best": args.bm25_best_system,
                "bm25_modernbert_pipeline": args.bm25_modernbert_pipeline_system,
                "hybrid": args.hybrid_system,
                "random": None if args.skip_random else args.random_system,
            },
            "variants_tested": VARIANTS,
            "metrics_tested": METRICS,
            "statistical_unit": "query",
            "test": "paired Student's t-test (two-sided)",
            "primary_comparison": {
                "variant": PRIMARY_VARIANT, "metric": PRIMARY_METRIC,
                "comparisons": [p[0] for p in main_pairs],
            },
            "comparison_families": {
                "main": [p[0] for p in main_pairs],
                "random_sanity": [p[0] for p in random_pairs],
                "bm25_pipeline_ablation": [p[0] for p in ablation_pairs],
            },
            "assumptions_and_limitations": (
                "Tests treat query groups as independent units. This is standard "
                "in offline IR evaluation, but real search-log queries may "
                "contain related or near-duplicate intents. WANDS absolute nDCG "
                "is not directly comparable to ESCI nDCG. WANDS is out-of-domain "
                "and is not used for model, pipeline, alpha, or hyperparameter tuning."),
        }, f, indent=2)

    # short console summary for the primary rows
    print()
    print(f"Primary comparison ({PRIMARY_VARIANT} {PRIMARY_METRIC}):")
    print(f"{'comparison':<68} {'mean_A':>7} {'mean_B':>7} {'mean_diff':>10} "
          f"{'t_statistic':>12} {'p_ttest':>12}")
    for _, r in primary_df.iterrows():
        print(f"{r.comparison:<68} {r.mean_A:>7.4f} {r.mean_B:>7.4f} "
              f"{r.mean_diff:>+10.4f} {r.t_statistic:>12.4f} {r.p_ttest:>12.4g}")

    print()
    print(f"Wrote results to {args.out_dir}/")


if __name__ == "__main__":
    main()
