"""
build_esci_english_splits.py
============================

Builds local train / validation / test Parquet files from the Amazon ESCI
Shopping Queries dataset, with no test queries leaking into training:

  - Loads the original ESCI `train` and `test` splits separately from HuggingFace.
  - Keeps only rows with product_locale == "us" and small_version == 1
    (the Task 1 small ranking subset).
  - test.parquet            = the filtered original ESCI test split, untouched.
  - train.parquet / val     = the filtered original ESCI train split, split
    by (product_locale, query_id) into (1 - val_frac) train / val_frac validation.

By default the filtered train and test are kept exactly as the official ESCI
README lists them, so the row and query counts match the published Task 1 US
totals. If a query_id happens to appear in both the filtered train and test
sets, the script just reports it; pass --drop-train-test-overlap-qids to
remove those query_ids from the train pool.

Usage
-----
    python build_esci_english_splits.py \
        --out-dir ./data/esci_english_splits \
        --seed 42 \
        --val-frac 0.20
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from datasets import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("build_splits")

LOCALE = "us"
SMALL_VERSION = 1

# Official ESCI Task 1 US counts, taken from the amazon-science/esci-data README.
OFFICIAL_US_TASK1 = {
    "train_queries": 20888,
    "train_rows": 419653,
    "test_queries": 8956,
    "test_rows": 181701,
    "total_queries": 29844,
    "total_rows": 601354,
}

KEEP_COLUMNS: List[str] = [
    "query_id",
    "query",
    "product_id",
    "product_locale",
    "esci_label",
    "product_title",
    "product_description",
    "product_bullet_point",
    "product_brand",
    "product_color",
    "small_version",
    "large_version",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--out-dir", type=str, default="./data/esci_english_splits")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.20,
        help="Share of original train queries to set aside for validation.",
    )
    p.add_argument(
        "--drop-train-test-overlap-qids",
        action="store_true",
        help="Drop any query_id that shows up in both the filtered train and "
             "test sets from the train pool. Keeps train/val and test fully "
             "separate, but the counts no longer match the official README.",
    )
    return p.parse_args()


def load_and_filter(split_name: str, source_label: str) -> Tuple[pd.DataFrame, int, int]:
    """Load one ESCI split, keep US + small_version==1, drop duplicate (qid, pid) rows.

    Returns (df, raw_row_count, n_duplicate_rows_dropped). The tasksource/esci
    copy on HuggingFace sometimes lists the same (query_id, product_id) more
    than once, while the official amazon-science/esci-data does not. Dropping
    those exact duplicates is what makes the row counts match the official
    README (20,888q/419,653r train; 8,956q/181,701r test).
    """
    log.info("Loading ESCI '%s' split from HuggingFace ...", split_name)
    df = load_dataset("tasksource/esci", split=split_name).to_pandas()
    n_raw = len(df)
    df = df[(df["product_locale"] == LOCALE) & (df["small_version"] == SMALL_VERSION)].copy()
    n_before_dedupe = len(df)
    df = df.drop_duplicates(subset=["product_locale", "query_id", "product_id"], keep="first").reset_index(drop=True)
    n_dupes_dropped = n_before_dedupe - len(df)
    log.info(
        "  '%s' raw=%d  after filter (locale=%s, small_version=%d): rows=%d "
        "(before duplicates removed=%d, duplicates removed=%d), queries=%d",
        split_name, n_raw, LOCALE, SMALL_VERSION, len(df), n_before_dedupe, n_dupes_dropped, df["query_id"].nunique(),
    )
    df["split_source"] = source_label
    return df, n_raw, n_dupes_dropped


def split_train_into_train_val(
    df_train: pd.DataFrame, val_frac: float, seed: int
) -> Dict[str, pd.DataFrame]:
    """Split the train pool into train and validation by (product_locale, query_id)."""
    group_keys = df_train[["product_locale", "query_id"]].drop_duplicates()
    groups = np.asarray(list(map(tuple, group_keys.values)), dtype=object)
    rng = np.random.RandomState(seed)
    groups = groups[rng.permutation(len(groups))]
    n_val = int(round(len(groups) * val_frac))
    val_groups = set(map(tuple, groups[:n_val]))

    row_keys = list(zip(df_train["product_locale"].values, df_train["query_id"].values))
    in_val = np.fromiter((k in val_groups for k in row_keys), dtype=bool, count=len(row_keys))

    return {
        "train": df_train[~in_val].reset_index(drop=True),
        "validation": df_train[in_val].reset_index(drop=True),
    }


def compute_overlaps(splits: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, int]]:
    """Count shared (locale, query_id) groups, shared query_ids, and shared query strings."""
    def groups(df): return set(map(tuple, df[["product_locale", "query_id"]].drop_duplicates().values))
    def qids(df): return set(df["query_id"].unique())

    tr, va, te = splits["train"], splits["validation"], splits["test"]
    g_tr, g_va, g_te = groups(tr), groups(va), groups(te)
    q_tr, q_va, q_te = qids(tr), qids(va), qids(te)

    return {
        "group_overlaps": {
            "train_val": len(g_tr & g_va),
            "train_test": len(g_tr & g_te),
            "val_test": len(g_va & g_te),
        },
        "query_id_overlaps": {
            "train_val": len(q_tr & q_va),
            "train_test": len(q_tr & q_te),
            "val_test": len(q_va & q_te),
        },
        "query_text_overlaps": {
            "train_val": len(set(tr["query"].astype(str)) & set(va["query"].astype(str))),
            "train_test": len(set(tr["query"].astype(str)) & set(te["query"].astype(str))),
            "val_test": len(set(va["query"].astype(str)) & set(te["query"].astype(str))),
        },
    }


def official_count_check(splits: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Compare our row and query counts to the official ESCI Task 1 US numbers."""
    tr, va, te = splits["train"], splits["validation"], splits["test"]
    tv_queries = int(tr["query_id"].nunique() + va["query_id"].nunique())
    tv_rows = int(len(tr) + len(va))
    te_queries = int(te["query_id"].nunique())
    te_rows = int(len(te))
    total_queries = tv_queries + te_queries
    total_rows = tv_rows + te_rows

    got = {
        "train_queries": tv_queries,
        "train_rows": tv_rows,
        "test_queries": te_queries,
        "test_rows": te_rows,
        "total_queries": total_queries,
        "total_rows": total_rows,
    }
    matches = {k: (got[k] == OFFICIAL_US_TASK1[k]) for k in OFFICIAL_US_TASK1}
    diffs = {k: got[k] - OFFICIAL_US_TASK1[k] for k in OFFICIAL_US_TASK1}
    return {"expected": OFFICIAL_US_TASK1, "got": got, "matches": matches, "diffs": diffs}


def save_outputs(
    splits: Dict[str, pd.DataFrame],
    out_dir: str,
    args: argparse.Namespace,
    raw_train_rows: int,
    raw_test_rows: int,
    overlaps: Dict[str, Dict[str, int]],
    official: Dict[str, object],
    n_dropped_overlap_qids: int,
    n_dupes_train: int,
    n_dupes_test: int,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    for name, df in splits.items():
        path = os.path.join(out_dir, f"{name}.parquet")
        df.to_parquet(path, index=False, engine="pyarrow")
        log.info("Saved %s -> %s  (%d rows)", name, path, len(df))

    counts = {
        name: {
            "n_rows": int(len(df)),
            "n_queries": int(df["query_id"].nunique()),
            "n_products": int(df["product_id"].nunique()),
        }
        for name, df in splits.items()
    }

    meta = {
        "created": datetime.now().isoformat(),
        "seed": args.seed,
        "locale_filter": LOCALE,
        "subset_filter": f"small_version == {SMALL_VERSION}",
        "train_source": "filtered original ESCI train split",
        "validation_source": "filtered original ESCI train split",
        "test_source": "filtered original ESCI test split (not randomly sampled)",
        "train_fraction_of_filtered_original_train_groups": round(1.0 - args.val_frac, 4),
        "validation_fraction_of_filtered_original_train_groups": round(args.val_frac, 4),
        "split_level": "(product_locale, query_id)",
        "merged_train_test_pool": False,
        "drop_train_test_overlap_qids": bool(args.drop_train_test_overlap_qids),
        "n_query_ids_dropped_from_train_due_to_test_overlap": n_dropped_overlap_qids,
        "raw_rows_before_filtering": {
            "original_train": raw_train_rows,
            "original_test": raw_test_rows,
        },
        "duplicate_rows_dropped_by_locale_qid_pid": {
            "original_train": n_dupes_train,
            "original_test": n_dupes_test,
        },
        "counts": counts,
        "overlaps": overlaps,
        "official_us_task1_check": official,
        "leakage_checks_passed_strict": (
            overlaps["group_overlaps"]["train_val"] == 0
            and overlaps["group_overlaps"]["train_test"] == 0
            and overlaps["group_overlaps"]["val_test"] == 0
        ),
        "columns": list(splits["train"].columns),
    }

    meta_path = os.path.join(out_dir, "split_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log.info("Saved metadata -> %s", meta_path)
    return meta_path


def main() -> None:
    args = parse_args()
    if not 0.0 < args.val_frac < 1.0:
        raise ValueError(f"--val-frac must be between 0 and 1; got {args.val_frac}")

    log.info("locale=%s  small_version==%d  val_frac=%.2f  seed=%d  drop_overlap=%s",
             LOCALE, SMALL_VERSION, args.val_frac, args.seed, args.drop_train_test_overlap_qids)

    df_train_full, n_raw_train, n_dupes_train = load_and_filter("train", "original_train")
    df_test_full, n_raw_test, n_dupes_test = load_and_filter("test", "original_test")

    keep = [c for c in KEEP_COLUMNS if c in df_train_full.columns] + ["split_source"]
    df_train_full = df_train_full[keep]
    df_test_full = df_test_full[keep]

    # Look for query_ids that show up in both the filtered train and test sets,
    # and optionally drop them from the train pool.
    overlap_qids = set(df_train_full["query_id"].unique()) & set(df_test_full["query_id"].unique())
    n_overlap_qids = len(overlap_qids)
    n_dropped_overlap_qids = 0
    if n_overlap_qids:
        log.warning("%d query_id(s) show up in both the filtered train and test sets.", n_overlap_qids)
        if args.drop_train_test_overlap_qids:
            df_train_full = df_train_full[~df_train_full["query_id"].isin(overlap_qids)].reset_index(drop=True)
            n_dropped_overlap_qids = n_overlap_qids
            log.warning("Removed %d overlapping query_id(s) from the train pool (--drop-train-test-overlap-qids).",
                        n_dropped_overlap_qids)
        else:
            log.warning("Keeping them. Pass --drop-train-test-overlap-qids to remove them from train.")

    parts = split_train_into_train_val(df_train_full, val_frac=args.val_frac, seed=args.seed)
    splits = {
        "train": parts["train"],
        "validation": parts["validation"],
        "test": df_test_full.reset_index(drop=True),
    }

    # We split train and validation ourselves, so they should never share queries.
    overlaps = compute_overlaps(splits)
    assert overlaps["group_overlaps"]["train_val"] == 0, \
        f"train and validation share {overlaps['group_overlaps']['train_val']} queries — that should never happen"

    # Quick sanity check on every row.
    for name, df in splits.items():
        assert (df["product_locale"] == LOCALE).all(), f"{name}: found non-us rows"
        assert (df["small_version"] == SMALL_VERSION).all(), f"{name}: found rows with small_version != 1"
    assert (splits["train"]["split_source"] == "original_train").all()
    assert (splits["validation"]["split_source"] == "original_train").all()
    assert (splits["test"]["split_source"] == "original_test").all()

    official = official_count_check(splits)

    save_outputs(
        splits, args.out_dir, args,
        raw_train_rows=n_raw_train,
        raw_test_rows=n_raw_test,
        overlaps=overlaps,
        official=official,
        n_dropped_overlap_qids=n_dropped_overlap_qids,
        n_dupes_train=n_dupes_train,
        n_dupes_test=n_dupes_test,
    )

    # ── Diagnostics ──────────────────────────────────────────────────────
    bar = "=" * 72
    print("\n" + bar)
    print(" build_esci_english_splits.py — summary")
    print(bar)
    print(f"  locale filter        : {LOCALE}")
    print(f"  subset filter        : small_version == {SMALL_VERSION}")
    print(f"  random seed          : {args.seed}")
    print(f"  validation fraction  : {args.val_frac:.2f}  (share of original train queries)")
    print(f"  drop overlap qids    : {args.drop_train_test_overlap_qids}")
    print()
    print(f"  raw train rows from HuggingFace          : {n_raw_train:>10}")
    print(f"  raw test  rows from HuggingFace          : {n_raw_test:>10}")
    print(f"  duplicate (locale, qid, pid) rows in tr. : {n_dupes_train:>10}")
    print(f"  duplicate (locale, qid, pid) rows in te. : {n_dupes_test:>10}")
    print(f"  train rows kept (us, small1)             : {len(df_train_full):>10}")
    print(f"  test  rows kept (us, small1)             : {len(df_test_full):>10}")
    print()
    for name in ("train", "validation", "test"):
        d = splits[name]
        print(f"  {name:<10}: {d['query_id'].nunique():>6} queries  | "
              f"{len(d):>8} rows  | {d['product_id'].nunique():>8} unique products")
    print()
    print("  Queries shared between filtered train and test (kept unless --drop-train-test-overlap-qids):")
    print(f"    query_ids in both filtered train and test : {n_overlap_qids}")
    print(f"    of those, removed from train pool         : {n_dropped_overlap_qids}")
    print()
    print("  Shared (locale, query_id) groups between splits (train/val must be 0):")
    for k, v in overlaps["group_overlaps"].items():
        print(f"    {k:<12}: {v}")
    print("  Shared query_ids between splits (info only):")
    for k, v in overlaps["query_id_overlaps"].items():
        print(f"    {k:<12}: {v}")
    print("  Shared query strings between splits (info only):")
    for k, v in overlaps["query_text_overlaps"].items():
        print(f"    {k:<12}: {v}")
    print()
    print("  Compare to official ESCI Task 1 US counts:")
    fmt = "    {label:<32}: {got:>8}  (official {exp:>8})  {verdict}"
    label_map = [
        ("train + validation queries", "train_queries"),
        ("train + validation rows",    "train_rows"),
        ("test queries",                "test_queries"),
        ("test rows",                   "test_rows"),
        ("total queries",               "total_queries"),
        ("total rows",                  "total_rows"),
    ]
    for label, key in label_map:
        got_v = official["got"][key]
        exp_v = official["expected"][key]
        diff = official["diffs"][key]
        verdict = "match" if official["matches"][key] else f"off by {diff:+d}"
        print(fmt.format(label=label, got=got_v, exp=exp_v, verdict=verdict))
    print()
    if all(official["matches"].values()):
        print("  All counts match the official ESCI numbers.")
    else:
        print("  Some counts do not match the official ESCI numbers — see above.")
    print(f"  Output dir: {os.path.abspath(args.out_dir)}")
    print(bar)


if __name__ == "__main__":
    main()
