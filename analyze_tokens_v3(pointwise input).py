"""Pair-level token analysis + dataset/evaluation stats for ESCI English.

This script now provides:
- pair token analysis for query + full product text (pointwise setting)
- dataset profile for local train/validation/test splits
- concentration bounds for mean nDCG@All, nDCG@10, and nDCG@20
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

FIELDS: List[str] = [
    "product_title",
    "product_description",
    "product_bullet_point",
    "product_brand",
    "product_color",
]

NDCG_METRICS = ("nDCG@All", "nDCG@10", "nDCG@20")
LABEL_ORDER = ("Exact", "Substitute", "Complement", "Irrelevant")
DEFAULT_LIMITS = [512, 576, 640, 704, 768, 832, 896, 960, 1024, 1400, 2048, 4096, 8192]


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(str(x) for x in value)
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _safe_pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return 100.0 * float(numerator) / float(denominator)


def _quantile(series: pd.Series, q: float) -> float:
    if series.empty:
        return 0.0
    return float(series.quantile(q))


def _hoeffding_radius(n_queries: int, delta: float, value_range: float = 1.0) -> float:
    if n_queries <= 0:
        return float("nan")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0,1), got {delta}")
    return value_range * math.sqrt(math.log(2.0 / delta) / (2.0 * n_queries))


def _read_metric_from_dict(d: Dict[str, Any], key: str) -> Optional[float]:
    if key not in d:
        return None
    try:
        value = float(d[key])
    except (TypeError, ValueError):
        return None
    if not (0.0 <= value <= 1.0):
        return None
    return value


def _load_observed_metrics_from_json(path: Path) -> Dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}

    candidates: List[Dict[str, Any]] = []
    for key in ("test_metrics", "best_val_metrics", "validation_metrics", "metrics"):
        if isinstance(payload.get(key), dict):
            candidates.append(payload[key])
    candidates.append(payload)

    out: Dict[str, float] = {}
    key_map = {
        "nDCG@All": ("graded_nDCG@All", "nDCG@All"),
        "nDCG@10": ("graded_nDCG@10", "nDCG@10"),
        "nDCG@20": ("graded_nDCG@20", "nDCG@20"),
    }
    for metric_name, keys in key_map.items():
        for candidate in candidates:
            for key in keys:
                value = _read_metric_from_dict(candidate, key)
                if value is not None:
                    out[metric_name] = value
                    break
            if metric_name in out:
                break
    return out


def _count_tokens(tokenizer, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False, truncation=False))


def _count_pair_tokens_batched(
    tokenizer,
    query_texts: List[str],
    product_texts: List[str],
    batch_size: int,
) -> np.ndarray:
    if len(query_texts) != len(product_texts):
        raise ValueError("query_texts and product_texts must have the same length.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    n = len(query_texts)
    out = np.empty(n, dtype=np.int32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        enc = tokenizer(
            query_texts[start:end],
            product_texts[start:end],
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        out[start:end] = np.fromiter(
            (len(ids) for ids in enc["input_ids"]),
            dtype=np.int32,
            count=(end - start),
        )
    return out


def _build_product_text_from_row(row: pd.Series) -> str:
    parts: List[str] = []
    for field in FIELDS:
        text = _normalize_text(row[field])
        if text:
            parts.append(text)
    return " ".join(parts)


def _sample_complete_query_groups(df: pd.DataFrame, n_queries: int, seed: int) -> pd.DataFrame:
    if n_queries <= 0:
        return df.copy()

    all_qids = df["query_id"].drop_duplicates().to_numpy()
    n_queries = min(n_queries, len(all_qids))
    rng = np.random.RandomState(seed)
    sampled_qids = rng.choice(all_qids, size=n_queries, replace=False)
    return df[df["query_id"].isin(sampled_qids)].copy()


def _compute_split_stats(df: pd.DataFrame) -> Dict[str, Any]:
    n_rows = int(len(df))
    n_queries = int(df["query_id"].nunique()) if "query_id" in df.columns else 0
    n_products = int(df["product_id"].nunique()) if "product_id" in df.columns else 0

    if "query_id" in df.columns and n_rows > 0:
        cands_per_query = df.groupby("query_id").size()
    else:
        cands_per_query = pd.Series(dtype=np.int32)

    label_counts = {}
    if "esci_label" in df.columns:
        label_counts = {
            str(k): int(v)
            for k, v in df["esci_label"].fillna("MISSING").astype(str).value_counts().items()
        }

    locale_counts = {}
    if "product_locale" in df.columns:
        locale_counts = {
            str(k): int(v)
            for k, v in df["product_locale"].fillna("MISSING").astype(str).value_counts().items()
        }

    source_row_counts = {}
    source_query_counts = {}
    if "split_source" in df.columns:
        source_row_counts = {
            str(k): int(v)
            for k, v in df["split_source"].fillna("MISSING").astype(str).value_counts().items()
        }
        query_source = (
            df[["query_id", "split_source"]]
            .dropna(subset=["split_source"])
            .drop_duplicates()
            .astype({"split_source": str})
        )
        if not query_source.empty:
            source_query_counts = {
                str(k): int(v) for k, v in query_source["split_source"].value_counts().items()
            }

    return {
        "n_rows": n_rows,
        "n_queries": n_queries,
        "n_products": n_products,
        "cands_per_query": {
            "min": int(cands_per_query.min()) if not cands_per_query.empty else 0,
            "max": int(cands_per_query.max()) if not cands_per_query.empty else 0,
            "mean": float(cands_per_query.mean()) if not cands_per_query.empty else 0.0,
            "median": float(cands_per_query.median()) if not cands_per_query.empty else 0.0,
            "p90": _quantile(cands_per_query, 0.90),
            "p95": _quantile(cands_per_query, 0.95),
            "p99": _quantile(cands_per_query, 0.99),
        },
        "label_counts": label_counts,
        "locale_counts": locale_counts,
        "source_row_counts": source_row_counts,
        "source_query_counts": source_query_counts,
    }


def _print_counts_with_pct(
    counts: Dict[str, int],
    total: int,
    preferred_order: Optional[List[str]] = None,
) -> None:
    printed = set()
    if preferred_order is not None:
        for key in preferred_order:
            value = int(counts.get(key, 0))
            printed.add(key)
            print(f"    {key:<12} {value:>10d} ({_safe_pct(value, total):6.2f}%)")

    for key in sorted(counts.keys()):
        if key in printed:
            continue
        value = int(counts[key])
        print(f"    {key:<12} {value:>10d} ({_safe_pct(value, total):6.2f}%)")


def _profile_dataset_splits(splits_dir: Path) -> Dict[str, Any]:
    split_names = ("train", "validation", "test")
    split_stats: Dict[str, Dict[str, Any]] = {}

    product_union: set[str] = set()
    global_label_counts: Dict[str, int] = defaultdict(int)
    global_locale_counts: Dict[str, int] = defaultdict(int)
    global_source_row_counts: Dict[str, int] = defaultdict(int)
    global_source_query_sets: Dict[str, set] = defaultdict(set)
    all_candidate_sizes: List[np.ndarray] = []

    for split_name in split_names:
        split_path = splits_dir / f"{split_name}.parquet"
        if not split_path.is_file():
            continue
        df = pd.read_parquet(split_path)
        split_stats[split_name] = _compute_split_stats(df)

        if "product_id" in df.columns:
            for pid in df["product_id"].dropna().astype(str).unique():
                product_union.add(pid)
        if "esci_label" in df.columns:
            for k, v in df["esci_label"].fillna("MISSING").astype(str).value_counts().items():
                global_label_counts[str(k)] += int(v)
        if "product_locale" in df.columns:
            for k, v in df["product_locale"].fillna("MISSING").astype(str).value_counts().items():
                global_locale_counts[str(k)] += int(v)
        if "split_source" in df.columns:
            source_series = df["split_source"].fillna("MISSING").astype(str)
            for k, v in source_series.value_counts().items():
                global_source_row_counts[str(k)] += int(v)
            qsrc = (
                df[["query_id", "split_source"]]
                .dropna(subset=["split_source"])
                .drop_duplicates()
                .astype({"split_source": str})
            )
            for source_name, source_group in qsrc.groupby("split_source"):
                global_source_query_sets[str(source_name)].update(source_group["query_id"].tolist())
        if "query_id" in df.columns:
            all_candidate_sizes.append(df.groupby("query_id").size().to_numpy(dtype=np.int32))

        del df

    combined_n_rows = int(sum(v["n_rows"] for v in split_stats.values()))
    combined_n_queries = int(sum(v["n_queries"] for v in split_stats.values()))
    if all_candidate_sizes:
        combined_candidates = np.concatenate(all_candidate_sizes, axis=0)
        combined_cands_series = pd.Series(combined_candidates)
    else:
        combined_cands_series = pd.Series(dtype=np.int32)

    split_meta_path = splits_dir / "split_meta.json"
    split_meta = None
    if split_meta_path.is_file():
        split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))

    return {
        "splits_dir": str(splits_dir),
        "split_stats": split_stats,
        "combined": {
            "n_rows": combined_n_rows,
            "n_queries": combined_n_queries,
            "n_unique_products": int(len(product_union)),
            "cands_per_query": {
                "min": int(combined_cands_series.min()) if not combined_cands_series.empty else 0,
                "max": int(combined_cands_series.max()) if not combined_cands_series.empty else 0,
                "mean": float(combined_cands_series.mean()) if not combined_cands_series.empty else 0.0,
                "median": float(combined_cands_series.median()) if not combined_cands_series.empty else 0.0,
                "p90": _quantile(combined_cands_series, 0.90),
                "p95": _quantile(combined_cands_series, 0.95),
                "p99": _quantile(combined_cands_series, 0.99),
            },
            "label_counts": dict(global_label_counts),
            "locale_counts": dict(global_locale_counts),
            "source_row_counts": dict(global_source_row_counts),
            "source_query_counts": {
                str(k): int(len(v)) for k, v in global_source_query_sets.items()
            },
        },
        "split_meta": split_meta,
    }


def _print_dataset_profile(profile: Dict[str, Any]) -> None:
    print("=== DATASET PROFILE (LOCAL ENGLISH SPLITS) ===")
    print(f"  Splits dir: {profile['splits_dir']}")
    split_meta = profile.get("split_meta")
    if isinstance(split_meta, dict):
        created = split_meta.get("created", "N/A")
        seed = split_meta.get("seed", "N/A")
        fractions = split_meta.get("split_fractions", {})
        print(f"  split_meta.json created: {created}")
        print(f"  Split seed: {seed}")
        if isinstance(fractions, dict):
            print(
                "  Target split fractions: "
                f"train={fractions.get('train', 'N/A')} "
                f"validation={fractions.get('validation', 'N/A')} "
                f"test={fractions.get('test', 'N/A')}"
            )
    print()

    split_stats = profile["split_stats"]
    for split_name in ("train", "validation", "test"):
        if split_name not in split_stats:
            continue
        split_entry = split_stats[split_name]
        cands = split_entry["cands_per_query"]
        print(f"  [{split_name}]")
        print(f"    rows (query-product pairs): {split_entry['n_rows']}")
        print(f"    unique queries:             {split_entry['n_queries']}")
        print(f"    unique products:            {split_entry['n_products']}")
        print(
            "    candidates/query: "
            f"mean={cands['mean']:.2f} median={cands['median']:.2f} "
            f"p90={cands['p90']:.0f} p95={cands['p95']:.0f} "
            f"min={cands['min']} max={cands['max']}"
        )

        if split_entry["label_counts"]:
            print("    ESCI label distribution:")
            _print_counts_with_pct(
                split_entry["label_counts"],
                split_entry["n_rows"],
                preferred_order=list(LABEL_ORDER),
            )
        if split_entry["source_row_counts"]:
            print("    Row sources (original ESCI split):")
            _print_counts_with_pct(split_entry["source_row_counts"], split_entry["n_rows"])
        if split_entry["source_query_counts"]:
            print("    Query sources (original ESCI split):")
            _print_counts_with_pct(split_entry["source_query_counts"], split_entry["n_queries"])
        print()

    combined = profile["combined"]
    combined_cands = combined["cands_per_query"]
    print("  [combined english pool]")
    print(f"    rows (query-product pairs): {combined['n_rows']}")
    print(f"    unique queries:             {combined['n_queries']}")
    print(f"    unique products:            {combined['n_unique_products']}")
    print(
        "    candidates/query: "
        f"mean={combined_cands['mean']:.2f} median={combined_cands['median']:.2f} "
        f"p90={combined_cands['p90']:.0f} p95={combined_cands['p95']:.0f} "
        f"min={combined_cands['min']} max={combined_cands['max']}"
    )
    if combined["source_row_counts"]:
        print("    English subset size by original ESCI split (rows):")
        _print_counts_with_pct(combined["source_row_counts"], combined["n_rows"])
    if combined["source_query_counts"]:
        print("    English subset size by original ESCI split (queries):")
        _print_counts_with_pct(combined["source_query_counts"], combined["n_queries"])
    print()


def _print_concentration_bounds(
    label: str,
    n_queries: int,
    deltas: List[float],
    observed_metrics: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    print(f"=== CONCENTRATION BOUNDS ({label}) ===")
    print(f"  Unit of analysis: query-level nDCG, n={n_queries} queries")
    print("  Bound: two-sided Hoeffding, assuming each query score is in [0,1]")
    print()

    summary_rows: List[Dict[str, Any]] = []
    for delta in deltas:
        eps = _hoeffding_radius(n_queries=n_queries, delta=delta, value_range=1.0)
        conf = (1.0 - delta) * 100.0
        print(f"  confidence={conf:6.2f}%  delta={delta:.5f}  epsilon={eps:.6f}")
        for metric in NDCG_METRICS:
            if observed_metrics and metric in observed_metrics:
                xhat = float(observed_metrics[metric])
                low = max(0.0, xhat - eps)
                high = min(1.0, xhat + eps)
                print(
                    f"    {metric:<8} estimate={xhat:.6f}  "
                    f"CI=[{low:.6f}, {high:.6f}]"
                )
                summary_rows.append(
                    {
                        "metric": metric,
                        "delta": delta,
                        "confidence": conf,
                        "epsilon": eps,
                        "estimate": xhat,
                        "lower": low,
                        "upper": high,
                    }
                )
            else:
                print(f"    {metric:<8} |empirical_mean - true_mean| <= {eps:.6f}")
                summary_rows.append(
                    {
                        "metric": metric,
                        "delta": delta,
                        "confidence": conf,
                        "epsilon": eps,
                    }
                )
        print()

    return {
        "scope": label,
        "n_queries": int(n_queries),
        "rows": summary_rows,
    }


def _run_token_analysis(args: argparse.Namespace) -> Dict[str, Any]:
    token_limits = sorted(set(args.token_limits))
    cols = ["query_id", "query", "product_id", *FIELDS]

    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    pair_special_tokens = tokenizer.num_special_tokens_to_add(pair=True)

    print(f"Reading split: {args.split_path}")
    df = pd.read_parquet(args.split_path, columns=cols)
    n_full_queries = int(df["query_id"].nunique())
    print(f"Total rows in split: {len(df)}")
    print(f"Unique queries in split: {n_full_queries}")
    print()

    work_df = _sample_complete_query_groups(df, n_queries=args.sample_queries, seed=args.seed)
    sampled_q = int(work_df["query_id"].nunique())
    print(
        f"Analyzing {len(work_df)} rows across {sampled_q} query groups "
        f"(sample-queries={args.sample_queries})"
    )
    print()

    unique_queries = (
        work_df[["query_id", "query"]]
        .drop_duplicates(subset=["query_id"])
        .copy()
    )
    unique_queries["_query_text"] = unique_queries["query"].apply(_normalize_text)
    unique_queries["_tok_query"] = unique_queries["_query_text"].apply(
        lambda x: _count_tokens(tokenizer, x)
    )
    query_tok_map = dict(zip(unique_queries["query_id"], unique_queries["_tok_query"]))
    query_text_map = dict(zip(unique_queries["query_id"], unique_queries["_query_text"]))
    work_df["_query_text"] = work_df["query_id"].map(query_text_map)
    work_df["_tok_query"] = work_df["query_id"].map(query_tok_map).astype(int)

    work_df["_product_all_fields_text"] = work_df.apply(_build_product_text_from_row, axis=1)
    work_df["_tok_product_all_fields"] = work_df["_product_all_fields_text"].apply(
        lambda x: _count_tokens(tokenizer, x)
    )

    work_df["_tok_pair_total_approx"] = (
        work_df["_tok_query"] + work_df["_tok_product_all_fields"] + pair_special_tokens
    )
    work_df["_tok_pair_total"] = _count_pair_tokens_batched(
        tokenizer=tokenizer,
        query_texts=work_df["_query_text"].tolist(),
        product_texts=work_df["_product_all_fields_text"].tolist(),
        batch_size=args.pair_token_batch_size,
    )
    work_df["_tok_pair_delta_exact_minus_approx"] = (
        work_df["_tok_pair_total"] - work_df["_tok_pair_total_approx"]
    )
    cands_per_query = work_df.groupby("query_id").size()
    work_df["_n_candidates_for_query"] = work_df["query_id"].map(cands_per_query).astype(int)

    print("=== PAIR TOKEN SUMMARY (query + all product fields, exact paired tokenization) ===")
    pair_tokens = work_df["_tok_pair_total"]
    print(f"  Mean:   {pair_tokens.mean():.1f}")
    print(f"  Median: {pair_tokens.median():.1f}")
    print(f"  Min:    {pair_tokens.min()}")
    print(f"  Max:    {pair_tokens.max()}")
    print(f"  P90:    {pair_tokens.quantile(0.90):.0f}")
    print(f"  P95:    {pair_tokens.quantile(0.95):.0f}")
    print(f"  P99:    {pair_tokens.quantile(0.99):.0f}")
    delta = work_df["_tok_pair_delta_exact_minus_approx"]
    print("  Exact-minus-approx delta (for old q+product+special estimate):")
    print(f"    Mean:   {delta.mean():.2f}")
    print(f"    Median: {delta.median():.2f}")
    print(f"    Min:    {delta.min()}")
    print(f"    Max:    {delta.max()}")
    print()

    print("=== CANDIDATES PER QUERY - candidate list size per query ===")
    print(f"  Queries analyzed:  {len(cands_per_query)}")
    print(f"  Min:    {cands_per_query.min()}  (fewest candidates for any query)")
    print(f"  Max:    {cands_per_query.max()}  (most candidates for any query)")
    print(f"  Mean:   {cands_per_query.mean():.1f}")
    print(f"  Median: {cands_per_query.median():.1f}")
    print(f"  P25:    {cands_per_query.quantile(0.25):.0f}")
    print(f"  P75:    {cands_per_query.quantile(0.75):.0f}")
    print(f"  P90:    {cands_per_query.quantile(0.90):.0f}")
    print(f"  P95:    {cands_per_query.quantile(0.95):.0f}")
    print(f"  P99:    {cands_per_query.quantile(0.99):.0f}")
    print()

    bucket_edges = [1, 5, 10, 20, 30, 50, 100]
    print("  Query count by candidate-size buckets:")
    prev = 0
    for bucket in bucket_edges:
        count = int(((cands_per_query > prev) & (cands_per_query <= bucket)).sum())
        pct = _safe_pct(count, len(cands_per_query))
        print(f"    {prev+1:>4d} - {bucket:<4d} candidates : {count:6d} queries ({pct:5.1f}%)")
        prev = bucket
    remainder = int((cands_per_query > prev).sum())
    pct = _safe_pct(remainder, len(cands_per_query))
    print(f"    {prev+1:>4d}+    candidates : {remainder:6d} queries ({pct:5.1f}%)")
    print()

    print(
        "  Queries downsampled by each --max-train-group-size cap "
        "(query candidate count > cap):"
    )
    max_cap = max(100, int(cands_per_query.max()))
    for cap in range(10, max_cap + 1, 10):
        n_over = int((cands_per_query > cap).sum())
        pct = _safe_pct(n_over, len(cands_per_query))
        print(
            f"    cap={cap:>4d}: {n_over:6d} / {len(cands_per_query)} queries "
            f"would be downsampled ({pct:.1f}%)"
        )
    print()

    total_pairs = len(work_df)
    print(
        "=== % OF QUERY-PRODUCT PAIRS OVER TOKEN LIMIT ===\n"
        "Each candidate product for a query contributes one pair, so a query with\n"
        "k candidates contributes k pairs to the denominator."
    )
    print(f"  Pair special tokens added by tokenizer: {pair_special_tokens} (reference only)")
    print(
        "  Pair length uses exact tokenizer(query, product) tokenization "
        "(no truncation)."
    )
    n_over_by_limit = {}
    for limit in token_limits:
        n_over = int((pair_tokens > limit).sum())
        n_over_by_limit[limit] = n_over
        pct_over = _safe_pct(n_over, total_pairs)
        print(
            f"  Pairs over {limit:5d}: {n_over:7d} / {total_pairs:7d} "
            f"({pct_over:6.2f}%)"
        )
    print()

    if 8192 in n_over_by_limit:
        n_over_8192 = n_over_by_limit[8192]
        pct_over_8192 = _safe_pct(n_over_8192, total_pairs)
        print("=== POINTWISE TAKEAWAY ===")
        print(
            "  ModernBERT (8192-token) overflow rate: "
            f"{n_over_8192} / {total_pairs} ({pct_over_8192:.2f}%)"
        )
        print()

    if args.worst_pairs > 0:
        print(f"=== WORST {args.worst_pairs} QUERY-PRODUCT PAIRS ===")
        worst_pairs = work_df.nlargest(args.worst_pairs, "_tok_pair_total")
        for _, row in worst_pairs.iterrows():
            print(
                f"  qid={row['query_id']}  pid={row['product_id']}  "
                f"cand_count={row['_n_candidates_for_query']}  "
                f"query_tok={row['_tok_query']}  product_tok={row['_tok_product_all_fields']}  "
                f"pair_tok={row['_tok_pair_total']}"
            )
        print()

    if args.pairs_output_csv is not None:
        out_cols = [
            "query_id",
            "query",
            "_query_text",
            "product_id",
            "_n_candidates_for_query",
            "_tok_query",
            "_tok_product_all_fields",
            "_tok_pair_total",
            "_tok_pair_total_approx",
            "_tok_pair_delta_exact_minus_approx",
            "_product_all_fields_text",
        ]
        args.pairs_output_csv.parent.mkdir(parents=True, exist_ok=True)
        work_df[out_cols].to_csv(args.pairs_output_csv, index=False)
        print(f"Saved pair-level stats to: {args.pairs_output_csv}")
        print()

    if args.print_pairs:
        to_print = work_df.sort_values(["query_id", "product_id"]).copy()
        if len(to_print) > args.max_pairs_to_print:
            print(
                f"Printing first {args.max_pairs_to_print} pairs out of {len(to_print)} "
                f"(set --max-pairs-to-print higher to print more)."
            )
            to_print = to_print.head(args.max_pairs_to_print)
        print("=== PAIR TOKEN LENGTHS (DETAILED) ===")
        for _, row in to_print.iterrows():
            print(
                f"  qid={row['query_id']}  pid={row['product_id']}  "
                f"cand_count={row['_n_candidates_for_query']}  "
                f"query_tok={row['_tok_query']}  product_tok={row['_tok_product_all_fields']}  "
                f"pair_tok={row['_tok_pair_total']}"
            )

    return {
        "active_split_path": str(args.split_path),
        "active_split_n_rows": int(len(df)),
        "active_split_n_queries": n_full_queries,
        "sampled_rows_for_token_analysis": int(len(work_df)),
        "sampled_queries_for_token_analysis": sampled_q,
    }


def _infer_split_name(split_path: Path, splits_dir: Path) -> Optional[str]:
    split_path_resolved = split_path.resolve()
    for split_name in ("train", "validation", "test"):
        candidate = (splits_dir / f"{split_name}.parquet").resolve()
        if split_path_resolved == candidate:
            return split_name
    return None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-path",
        type=Path,
        default=Path("./data/esci_english_splits/test.parquet"),
        help="Parquet split used for pair-token analysis.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("./data/esci_english_splits"),
        help="Directory containing train.parquet, validation.parquet, and test.parquet.",
    )
    parser.add_argument(
        "--skip-dataset-profile",
        action="store_true",
        help="Skip train/validation/test dataset profile printout.",
    )
    parser.add_argument(
        "--skip-token-analysis",
        action="store_true",
        help="Skip pair-token analysis and only print dataset/bound summaries.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="answerdotai/ModernBERT-base",
        help="Tokenizer model name.",
    )
    parser.add_argument(
        "--sample-queries",
        type=int,
        default=500,
        help=(
            "Sample this many complete query groups for token analysis. "
            "Use <= 0 to analyze all query groups."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument(
        "--token-limits",
        type=int,
        nargs="+",
        default=DEFAULT_LIMITS,
        help="Token limits to test for pair overflow percentages.",
    )
    parser.add_argument(
        "--pair-token-batch-size",
        type=int,
        default=256,
        help="Batch size for exact pair tokenization using tokenizer(query, product).",
    )
    parser.add_argument(
        "--print-pairs",
        dest="print_pairs",
        action="store_true",
        help="Print pair-level token lengths (verbose).",
    )
    parser.add_argument(
        "--no-print-pairs",
        dest="print_pairs",
        action="store_false",
        help="Skip pair-level token length printout.",
    )
    parser.set_defaults(print_pairs=False)
    parser.add_argument(
        "--worst-pairs",
        type=int,
        default=0,
        help="Print top-N longest query-product pairs. Use 0 to skip.",
    )
    parser.add_argument(
        "--max-pairs-to-print",
        type=int,
        default=10_000,
        help="Max pair rows to print when --print-pairs is enabled.",
    )
    parser.add_argument(
        "--pairs-output-csv",
        type=Path,
        default=None,
        help="Optional CSV path to save pair-level token stats.",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.05,
        help="Primary concentration-bound delta (confidence = 1-delta).",
    )
    parser.add_argument(
        "--extra-deltas",
        type=float,
        nargs="*",
        default=[0.10, 0.01, 0.001],
        help="Additional deltas for concentration-bound reporting.",
    )
    parser.add_argument(
        "--observed-ndcg-all",
        type=float,
        default=None,
        help="Optional observed mean nDCG@All in [0,1] for interval printout.",
    )
    parser.add_argument(
        "--observed-ndcg-10",
        type=float,
        default=None,
        help="Optional observed mean nDCG@10 in [0,1] for interval printout.",
    )
    parser.add_argument(
        "--observed-ndcg-20",
        type=float,
        default=None,
        help="Optional observed mean nDCG@20 in [0,1] for interval printout.",
    )
    parser.add_argument(
        "--observed-metrics-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON file containing nDCG metrics. The script looks for "
            "graded_nDCG@All/@10/@20 in test_metrics, best_val_metrics, or top level."
        ),
    )
    parser.add_argument(
        "--observed-metrics-scope",
        type=str,
        choices=("split_path", "test"),
        default="split_path",
        help="Which query-count scope to use for observed-metric intervals.",
    )
    parser.add_argument(
        "--summary-output-json",
        type=Path,
        default=None,
        help="Optional path to save a machine-readable summary JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    deltas = sorted(set([args.delta] + list(args.extra_deltas)))
    for delta in deltas:
        if not (0.0 < delta < 1.0):
            raise ValueError(f"All deltas must be in (0,1). Invalid value: {delta}")

    observed_metrics: Dict[str, float] = {}
    if args.observed_metrics_json is not None:
        if not args.observed_metrics_json.is_file():
            raise FileNotFoundError(f"Observed metrics JSON not found: {args.observed_metrics_json}")
        observed_metrics.update(_load_observed_metrics_from_json(args.observed_metrics_json))

    direct_metrics = {
        "nDCG@All": args.observed_ndcg_all,
        "nDCG@10": args.observed_ndcg_10,
        "nDCG@20": args.observed_ndcg_20,
    }
    for metric_name, value in direct_metrics.items():
        if value is None:
            continue
        if not (0.0 <= float(value) <= 1.0):
            raise ValueError(f"{metric_name} must be in [0,1], got {value}")
        observed_metrics[metric_name] = float(value)

    dataset_profile: Optional[Dict[str, Any]] = None
    if not args.skip_dataset_profile:
        dataset_profile = _profile_dataset_splits(args.splits_dir)
        _print_dataset_profile(dataset_profile)

    token_summary: Dict[str, Any] = {}
    if not args.skip_token_analysis:
        token_summary = _run_token_analysis(args)
    else:
        if not args.split_path.is_file():
            raise FileNotFoundError(f"Split file not found: {args.split_path}")
        df_min = pd.read_parquet(args.split_path, columns=["query_id"])
        token_summary["active_split_path"] = str(args.split_path)
        token_summary["active_split_n_rows"] = int(len(df_min))
        token_summary["active_split_n_queries"] = int(df_min["query_id"].nunique())
        del df_min

    bounds_out: List[Dict[str, Any]] = []

    split_name_for_path = _infer_split_name(args.split_path, args.splits_dir)
    if args.observed_metrics_scope == "split_path":
        observed_scope_nq = int(token_summary["active_split_n_queries"])
        observed_scope_label = f"split_path={args.split_path}"
    else:
        if dataset_profile is None or args.observed_metrics_scope not in dataset_profile["split_stats"]:
            raise ValueError(
                f"Requested observed-metrics-scope '{args.observed_metrics_scope}' "
                "is unavailable. Enable dataset profile and ensure the split exists."
            )
        observed_scope_nq = int(dataset_profile["split_stats"][args.observed_metrics_scope]["n_queries"])
        observed_scope_label = f"split={args.observed_metrics_scope}"

    bounds_out.append(
        _print_concentration_bounds(
            label=f"active_scope_for_nDCG_bounds ({observed_scope_label})",
            n_queries=observed_scope_nq,
            deltas=deltas,
            observed_metrics=observed_metrics if observed_metrics else None,
        )
    )

    print("=== REPORT NOTE ===")
    print(
        "  Concentration bounds are for query-level mean nDCG and use Hoeffding.\n"
        "  They apply to nDCG@All, nDCG@10, and nDCG@20 because each query-level\n"
        "  score is bounded in [0,1]."
    )
    if split_name_for_path is not None:
        print(
            f"  Active --split-path maps to named split '{split_name_for_path}' "
            f"with {token_summary['active_split_n_queries']} queries."
        )
    print()

    if args.summary_output_json is not None:
        payload = {
            "dataset_profile": dataset_profile,
            "token_summary": token_summary,
            "observed_metrics": observed_metrics,
            "deltas": deltas,
            "bounds": bounds_out,
        }
        args.summary_output_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output_json.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        print(f"Saved summary JSON to: {args.summary_output_json}")


if __name__ == "__main__":
    main()
