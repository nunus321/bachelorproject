"""
bm25_test_us_vespa_like_title_description.py
============================================

Vespa-blog-style BM25 candidate reranking on the Amazon ESCI English test set.

This is intentionally a separate script from bm25_test_all_locales_no_preproc.py.
It matches the Vespa blog setup more closely:

  - official raw ESCI parquet files, not the HuggingFace mirror
  - product_locale == "us"
  - split == "test"
  - small_version == 1
  - candidate reranking only: rank the judged products for each query
  - product fields: title + description
  - BM25 corpus statistics from the full US product catalog

It reports several nDCG variants because the Vespa post describes E/S/C/I labels
as numeric levels, but its random baseline is closest to an Exact-vs-rest nDCG.
The "exact_nDCG" metric is the most useful number to compare against the Vespa
figure; "paper_nDCG" uses the ESCI paper gains E=1, S=.1, C=.01, I=0.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from text_preproc import BASIC_TOKEN_RE, clean_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("bm25_us_vespa_like")

FIELDS = ("product_title", "product_description")
DEFAULT_DATASET_DIR = "../bachelorproject(OLD)"

GAIN_SCHEMES = {
    "exact": {"E": 1.0, "S": 0.0, "C": 0.0, "I": 0.0},
    "paper": {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0},
    "vespa_levels": {"E": 4.0, "S": 3.0, "C": 2.0, "I": 1.0},
    "official_trec_levels": {"E": 4.0, "S": 2.0, "C": 3.0, "I": 1.0},
}


def preprocess(text: str, lowercase: bool) -> List[str]:
    text = clean_text(text)
    if lowercase:
        text = text.lower()
    return BASIC_TOKEN_RE.findall(text)


def dcg_from_gains(gains: Sequence[float], k: int | None = None) -> float:
    if k is not None:
        gains = gains[:k]
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_from_ranked_gains(ranked_gains: Sequence[float], all_gains: Sequence[float], k: int | None = None) -> float:
    dcg = dcg_from_gains(ranked_gains, k)
    ideal = sorted(all_gains, reverse=True)
    idcg = dcg_from_gains(ideal, k)
    return 0.0 if idcg == 0 else dcg / idcg


class CatalogBM25ForCandidates:
    def __init__(self, k1=1.5, b=0.75, epsilon=0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.tf: Dict[str, Dict[str, int]] = {}
        self.dl: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.avgdl = 1.0
        self.avg_idf = 0.0

    def fit_from_products(
        self,
        products: pd.DataFrame,
        candidate_product_ids: set[str],
        lowercase: bool,
    ) -> "CatalogBM25ForCandidates":
        df: Dict[str, int] = defaultdict(int)
        total_dl = 0
        n_docs = 0
        n_candidate_docs_kept = 0

        for row in products.itertuples(index=False):
            pid = str(row.product_id)
            toks: List[str] = []
            for field in FIELDS:
                toks.extend(preprocess(getattr(row, field, ""), lowercase=lowercase))

            counts: Dict[str, int] = defaultdict(int)
            for tok in toks:
                counts[tok] += 1

            dl = len(toks)
            total_dl += dl
            n_docs += 1
            for tok in counts:
                df[tok] += 1

            if pid in candidate_product_ids:
                self.tf[pid] = dict(counts)
                self.dl[pid] = dl
                n_candidate_docs_kept += 1

        self.avgdl = total_dl / n_docs if n_docs else 1.0
        self.idf = {tok: math.log((n_docs - freq + 0.5) / (freq + 0.5)) for tok, freq in df.items()}
        self.avg_idf = float(np.mean(list(self.idf.values()))) if self.idf else 0.0
        log.info(
            "  fitted BM25 stats: %d US catalog docs, %d terms, %d candidate docs kept",
            n_docs,
            len(self.idf),
            n_candidate_docs_kept,
        )
        return self

    def score(self, q_tokens: Sequence[str], product_id: str) -> float:
        tf = self.tf.get(product_id)
        if not tf:
            return 0.0
        dl = self.dl[product_id]
        score = 0.0
        for tok in q_tokens:
            f = tf.get(tok, 0)
            if f == 0:
                continue
            idf = self.idf.get(tok, 0.0)
            if idf < 0:
                idf = self.epsilon * self.avg_idf
            score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return score


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    p.add_argument("--out-dir", default="./runs/bm25_us_vespa_like_title_description")
    p.add_argument("--max-queries", type=int, default=0, help="0 = use all 8,956 US test-small queries.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--epsilon", type=float, default=0.25)
    p.add_argument("--lowercase", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def load_us_test_small(dataset_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    examples_path = os.path.join(dataset_dir, "shopping_queries_dataset_examples.parquet")
    products_path = os.path.join(dataset_dir, "shopping_queries_dataset_products.parquet")
    if not os.path.exists(examples_path) or not os.path.exists(products_path):
        raise FileNotFoundError(
            "Expected shopping_queries_dataset_examples.parquet and "
            f"shopping_queries_dataset_products.parquet in {dataset_dir!r}"
        )

    examples = pd.read_parquet(
        examples_path,
        columns=["query_id", "query", "product_id", "product_locale", "esci_label", "small_version", "split"],
    )
    examples = examples[
        (examples["product_locale"] == "us")
        & (examples["split"] == "test")
        & (examples["small_version"] == 1)
    ].reset_index(drop=True)

    products = pd.read_parquet(products_path, columns=["product_id", "product_locale", *FIELDS])
    products = products[products["product_locale"] == "us"].reset_index(drop=True)
    return examples, products


def build_queries(examples: pd.DataFrame) -> Dict[int, Dict]:
    queries: Dict[int, Dict] = {}
    for row in examples.itertuples(index=False):
        qid = int(row.query_id)
        if qid not in queries:
            queries[qid] = {"query": clean_text(row.query), "candidates": []}
        queries[qid]["candidates"].append({"product_id": str(row.product_id), "label": str(row.esci_label)})
    return queries


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    log.info("Loading official ESCI US test-small data...")
    examples, products = load_us_test_small(args.dataset_dir)
    queries = build_queries(examples)
    log.info("  examples: %d rows, %d queries", len(examples), len(queries))
    log.info("  US catalog products: %d", len(products))
    log.info("  label distribution: %s", examples["esci_label"].value_counts().to_dict())

    if args.max_queries > 0 and len(queries) > args.max_queries:
        rng = np.random.RandomState(args.seed)
        keep = set(rng.choice(sorted(queries), size=args.max_queries, replace=False).tolist())
        queries = {qid: queries[qid] for qid in keep}
        log.info("  subsampled to %d queries", len(queries))

    candidate_product_ids = {c["product_id"] for q in queries.values() for c in q["candidates"]}
    qtokens = {qid: preprocess(q["query"], lowercase=args.lowercase) for qid, q in queries.items()}

    log.info("Fitting BM25 with US catalog statistics over title+description...")
    bm25 = CatalogBM25ForCandidates(args.k1, args.b, args.epsilon).fit_from_products(
        products,
        candidate_product_ids,
        lowercase=args.lowercase,
    )

    metrics = {
        scheme: {"10": [], "20": [], "All": []}
        for scheme in GAIN_SCHEMES
    }
    tie_stats = {"queries": 0, "any_ties": 0, "all_tied": 0, "all_zero": 0}

    for qid, q in queries.items():
        scored = [(c["product_id"], bm25.score(qtokens[qid], c["product_id"])) for c in q["candidates"]]
        scores = [score for _, score in scored]
        tie_stats["queries"] += 1
        if len(set(scores)) < len(scores):
            tie_stats["any_ties"] += 1
        if len(set(scores)) == 1:
            tie_stats["all_tied"] += 1
        if all(score == 0 for score in scores):
            tie_stats["all_zero"] += 1

        scored.sort(key=lambda item: (-item[1], item[0]))
        label_of = {c["product_id"]: c["label"] for c in q["candidates"]}
        all_labels = [c["label"] for c in q["candidates"]]
        ranked_labels = [label_of[pid] for pid, _ in scored]

        for scheme, gains in GAIN_SCHEMES.items():
            all_gains = [float(gains[label]) for label in all_labels]
            ranked_gains = [float(gains[label]) for label in ranked_labels]
            metrics[scheme]["10"].append(ndcg_from_ranked_gains(ranked_gains, all_gains, k=10))
            metrics[scheme]["20"].append(ndcg_from_ranked_gains(ranked_gains, all_gains, k=20))
            metrics[scheme]["All"].append(ndcg_from_ranked_gains(ranked_gains, all_gains, k=None))

    summary = {
        scheme: {
            f"nDCG@{k}": float(np.mean(vals)) if vals else None
            for k, vals in scores.items()
        } | {"n_queries_evaluated": len(scores["All"])}
        for scheme, scores in metrics.items()
    }

    print("\n" + "=" * 78)
    print(" BM25 Vespa-like candidate reranking on ESCI US test-small")
    print("=" * 78)
    print(f"  queries evaluated : {summary['exact']['n_queries_evaluated']}")
    print(f"  rows              : {len(examples)}")
    print(f"  fields            : title + description")
    print(f"  lowercase         : {args.lowercase}")
    print(f"  BM25 params       : k1={args.k1}, b={args.b}, epsilon={args.epsilon}")
    print("\n  Metrics:")
    print(f"   exact_nDCG@All          : {summary['exact']['nDCG@All']:.6f}")
    print(f"   exact_nDCG@10/@20       : {summary['exact']['nDCG@10']:.6f} / {summary['exact']['nDCG@20']:.6f}")
    print(f"   paper_ESCI_nDCG@All     : {summary['paper']['nDCG@All']:.6f}")
    print(f"   vespa_levels_nDCG@All   : {summary['vespa_levels']['nDCG@All']:.6f}")
    print(f"   official_levels_nDCG@All: {summary['official_trec_levels']['nDCG@All']:.6f}")
    print("\n  Tie diagnostics:")
    print(
        f"   any_ties={tie_stats['any_ties']}/{tie_stats['queries']}, "
        f"all_tied={tie_stats['all_tied']}/{tie_stats['queries']}, "
        f"all_zero={tie_stats['all_zero']}/{tie_stats['queries']}"
    )
    print("=" * 78)

    out_json = os.path.join(args.out_dir, "bm25_us_vespa_like_title_description_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "comparison_target": "Vespa blog: English test split, candidate reranking, BM25(title)+BM25(description)",
            "dataset": "official ESCI raw parquet",
            "filters": {"product_locale": "us", "split": "test", "small_version": 1},
            "n_rows": int(len(examples)),
            "n_queries": int(len(queries)),
            "fields": list(FIELDS),
            "bm25_corpus_statistics": "all US products from shopping_queries_dataset_products.parquet",
            "lowercase": args.lowercase,
            "bm25_params": {"k1": args.k1, "b": args.b, "epsilon": args.epsilon},
            "gain_schemes": GAIN_SCHEMES,
            "metrics": summary,
            "tie_diagnostics": tie_stats,
            "label_distribution": {str(k): int(v) for k, v in examples["esci_label"].value_counts().items()},
        }, f, indent=2)
    log.info("Saved -> %s", out_json)


if __name__ == "__main__":
    main()
