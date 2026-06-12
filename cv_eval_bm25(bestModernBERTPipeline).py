"""5-fold CV of BM25 using the ModernBERT-selected pipeline.

Uses the same folds as cv_compare_bm25_modernbert(bestBM25Pipeline).py and
cv_eval_fixed_modernbert_hybrid(bestModernBERTPipeline).py so the per-fold
numbers line up across scripts. BM25 IDF is fit per fold on the held-out
fold's products.

The pipeline here is the ModernBERT-selected one (title + brand + color +
bullet_points, clean_text > normalize_units > ascii_fold then tokenize, no
stemming, no lowercasing) used as a BM25 ablation. The BM25-selected pipeline
is still the main BM25 baseline.

Nothing is trained; BM25 has no learnable parameters.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from itertools import combinations
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import ndcg_score as sklearn_ndcg_score
from sklearn.model_selection import KFold

from text_preproc import (
    BASIC_TOKEN_RE, GRADED_GAINS,
    ascii_fold, clean_text, normalize_units,
)


METRICS = ("graded_nDCG@10", "graded_nDCG@20", "graded_nDCG@All")

PIPELINE_CONFIG = {
    "pipeline_id": "P2_light_norm_high_signal (applied to BM25)",
    "fields": ("title", "brand", "color", "bullet_points"),
    "preprocessing": "clean_text > normalize_units > ascii_fold | TOK (BASIC_TOKEN_RE); no lower, no stem",
}

PARQUET_COLUMNS = [
    "query_id", "product_id", "query", "esci_label",
    "product_title", "product_brand", "product_color", "product_bullet_point",
]

FIELD_TO_COLUMN = {
    "title": "product_title",
    "brand": "product_brand",
    "color": "product_color",
    "bullet_points": "product_bullet_point",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data-dir", default="./data/esci_english_splits")
    p.add_argument("--out-dir", default="./runs/cv_bm25_bestModernBERTPipeline")
    p.add_argument("--k-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-queries", type=int, default=0,
                   help="Match the other CV scripts' value to keep folds aligned.")
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--epsilon", type=float, default=0.25)
    p.add_argument(
        "--saved-fold-metrics",
        default=None,
        help="Optional fold_metrics.csv from a previous run with per-fold rows for "
             "bm25 / modernbert / hybrid. If given, paired tests are run across all "
             "systems on the 5 fold-level differences.",
    )
    return p.parse_args()


# ModernBERT-selected pipeline, used here as BM25 preprocessing

def mb_pipeline_text(text: str) -> str:
    """clean text, normalize units, ASCII fold, collapse whitespace.
    Keeps case; no stemming, no lowercasing, no punctuation stripping."""
    text = clean_text(text)
    text = normalize_units(text)
    text = ascii_fold(text)
    return " ".join(text.split())


def mb_pipeline_tokens(text: str) -> List[str]:
    return BASIC_TOKEN_RE.findall(mb_pipeline_text(text))


def product_tokens(fields: Dict[str, str]) -> List[str]:
    tokens: List[str] = []
    for f in PIPELINE_CONFIG["fields"]:
        tokens.extend(mb_pipeline_tokens(fields.get(f, "")))
    return tokens


# BM25 with Robertson IDF and an epsilon floor on negative IDF

class BM25:
    def __init__(self, k1: float, b: float, epsilon: float):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.tf: Dict[str, Dict[str, int]] = {}
        self.dl: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.avg_idf = 0.0
        self.avgdl = 1.0

    def index_documents(self, corpus: Dict[str, List[str]]) -> None:
        for pid, tokens in corpus.items():
            counts: Dict[str, int] = defaultdict(int)
            for t in tokens:
                counts[t] += 1
            self.tf[pid] = dict(counts)
            self.dl[pid] = len(tokens)

    def fit_idf(self, fit_pids: Iterable[str]) -> None:
        df: Dict[str, int] = defaultdict(int)
        total_dl = 0
        n_docs = 0
        for pid in fit_pids:
            tf = self.tf.get(pid)
            if tf is None:
                continue
            n_docs += 1
            total_dl += self.dl[pid]
            for token in tf:
                df[token] += 1
        self.avgdl = total_dl / n_docs if n_docs else 1.0
        self.idf = {
            token: math.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            for token, doc_freq in df.items()
        }
        self.avg_idf = float(np.mean(list(self.idf.values()))) if self.idf else 0.0

    def score(self, q_tokens: Sequence[str], pid: str) -> float:
        tf = self.tf.get(pid)
        if not tf:
            return 0.0
        dl = self.dl[pid]
        s = 0.0
        for w in q_tokens:
            f = tf.get(w, 0)
            if f == 0:
                continue
            idf = self.idf.get(w, 0.0)
            if idf < 0:
                idf = self.epsilon * self.avg_idf
            s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


# data loading; same shape as the other CV scripts

def load_combined(data_dir: str) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, Any]]]:
    products: Dict[str, Dict[str, str]] = {}
    queries: Dict[str, Dict[str, Any]] = {}
    for split_name in ("train", "validation", "test"):
        path = os.path.join(data_dir, f"{split_name}.parquet")
        print(f"  loading {path}")
        df = pd.read_parquet(path, columns=PARQUET_COLUMNS)
        for row in df.itertuples(index=False):
            pid = str(row.product_id)
            if pid not in products:
                products[pid] = {alias: clean_text(getattr(row, col, ""))
                                 for alias, col in FIELD_TO_COLUMN.items()}
            qid = f"{split_name}_{int(row.query_id)}"
            if qid not in queries:
                queries[qid] = {"query": clean_text(row.query), "candidates": []}
            queries[qid]["candidates"].append({"product_id": pid, "label": str(row.esci_label)})
    n_cands = sum(len(q["candidates"]) for q in queries.values())
    print(f"  combined: {len(queries)} queries, {len(products)} products, {n_cands} rows")
    return products, queries


def subsample_queries(products, queries, max_queries, seed):
    all_qids = sorted(queries)
    if max_queries <= 0 or len(all_qids) <= max_queries:
        return products, queries, all_qids
    rng = np.random.RandomState(seed)
    selected = sorted(rng.choice(all_qids, size=max_queries, replace=False).tolist())
    queries = {qid: queries[qid] for qid in selected}
    needed = {c["product_id"] for q in queries.values() for c in q["candidates"]}
    products = {pid: products[pid] for pid in needed if pid in products}
    print(f"  subsampled before folding: {len(selected)} queries, {len(products)} products")
    return products, queries, selected


# nDCG

def ndcg_at_ks(gains: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray([gains], dtype=np.float64)
    y_score = np.asarray([scores], dtype=np.float64)
    return {
        "graded_nDCG@10": float(sklearn_ndcg_score(y_true, y_score, k=10)),
        "graded_nDCG@20": float(sklearn_ndcg_score(y_true, y_score, k=20)),
        "graded_nDCG@All": float(sklearn_ndcg_score(y_true, y_score)),
    }


# CSV writer

def write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path}")


# fold-level paired tests
# Statistical unit is the fold. With 5 folds, a sign-flip permutation has only
# 32 patterns so the smallest two-sided permutation p-value is 2/32 = 0.0625.
# That's why we use paired t-test and Wilcoxon here. These fold-level p-values
# are about split-to-split stability; the strong test is query-level.

def holm(pvals: List[float]) -> List[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    adj = [0.0] * n
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (n - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def paired_fold_test(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Paired tests on per-fold values (a vs b, aligned by fold)."""
    diff = a - b
    n = len(diff)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0

    if n > 1 and std_diff > 0:
        t_stat, p_t = stats.ttest_rel(a, b)
        se = std_diff / math.sqrt(n)
        tcrit = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean_diff - tcrit * se, mean_diff + tcrit * se
    else:
        t_stat, p_t = float("nan"), float("nan")
        ci_lo, ci_hi = float("nan"), float("nan")

    if n >= 2 and np.any(diff != 0):
        try:
            w = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
            w_stat, p_w = float(w.statistic), float(w.pvalue)
        except ValueError:
            w_stat, p_w = float("nan"), float("nan")
    else:
        w_stat, p_w = float("nan"), float("nan")

    return {
        "n_folds": n,
        "mean_A": float(np.mean(a)),
        "mean_B": float(np.mean(b)),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "ci_low_95_t": float(ci_lo),
        "ci_high_95_t": float(ci_hi),
        "t_statistic": float(t_stat) if not math.isnan(t_stat) else float("nan"),
        "p_ttest": float(p_t) if not math.isnan(p_t) else float("nan"),
        "wilcoxon_statistic": w_stat,
        "p_wilcoxon": p_w,
    }


def load_saved_fold_metrics(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"fold", "system"} | set(METRICS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"--saved-fold-metrics is missing columns {missing}. Got: {list(df.columns)}")
    df["fold"] = df["fold"].astype(int)
    return df[["fold", "system", *METRICS]].copy()


# main

def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 88)
    print("True k-fold CV: BM25 using the ModernBERT-selected pipeline")
    print(f"Pipeline:   {PIPELINE_CONFIG['pipeline_id']} | "
          f"{'+'.join(PIPELINE_CONFIG['fields'])} | {PIPELINE_CONFIG['preprocessing']}")
    print(f"k={args.k_folds} | seed={args.seed} | max_queries={args.max_queries or 'all'}")
    print("=" * 88)

    print("\n[1/4] Loading data")
    products, queries = load_combined(args.data_dir)
    products, queries, all_qids = subsample_queries(products, queries, args.max_queries, args.seed)

    print("\n[2/4] Preprocessing products and queries (ModernBERT pipeline applied to BM25)")
    bm25_tokens_by_pid: Dict[str, List[str]] = {pid: product_tokens(p) for pid, p in products.items()}
    bm25_query_tokens: Dict[str, List[str]] = {
        qid: mb_pipeline_tokens(queries[qid]["query"]) for qid in all_qids
    }
    bm25 = BM25(k1=args.k1, b=args.b, epsilon=args.epsilon)
    bm25.index_documents(bm25_tokens_by_pid)

    cv_qids = [qid for qid in all_qids if not qid.startswith("validation_")]
    val_qids = [qid for qid in all_qids if qid.startswith("validation_")]
    print(f"\n[3/4] Running {args.k_folds} folds over {len(cv_qids)} train+test queries "
          f"({len(val_qids)} validation queries excluded from outer eval)")

    fold_metric_rows: List[Dict[str, Any]] = []
    kfold = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
    for fold_idx, (_, eval_idx) in enumerate(kfold.split(cv_qids), start=1):
        eval_qids = [cv_qids[i] for i in eval_idx]
        eval_pids = {c["product_id"] for qid in eval_qids for c in queries[qid]["candidates"]}
        bm25.fit_idf(eval_pids)

        per_q: List[Dict[str, float]] = []
        for qid in eval_qids:
            cands = queries[qid]["candidates"]
            gains = np.asarray([float(GRADED_GAINS.get(c["label"], 0)) for c in cands], dtype=np.float64)
            if len(cands) < 2 or gains.sum() == 0:
                continue
            scores = np.asarray(
                [bm25.score(bm25_query_tokens[qid], c["product_id"]) for c in cands],
                dtype=np.float64,
            )
            per_q.append(ndcg_at_ks(gains, scores))

        if not per_q:
            raise ValueError(f"Fold {fold_idx} has no evaluable queries.")
        row = {"fold": fold_idx, "system": "bm25_modernbert_pipeline",
               "n_queries_evaluated": len(per_q)}
        for m in METRICS:
            row[m] = float(np.mean([q[m] for q in per_q]))
        fold_metric_rows.append(row)
        print(f"  fold {fold_idx}/{args.k_folds}: n={len(per_q)}  "
              f"nDCG@10={row['graded_nDCG@10']:.4f}  nDCG@20={row['graded_nDCG@20']:.4f}  "
              f"nDCG@All={row['graded_nDCG@All']:.4f}")

    # across-fold summary
    print("\n[4/4] Summarizing across folds")
    summary_row: Dict[str, Any] = {"system": "bm25_modernbert_pipeline", "n_folds": len(fold_metric_rows)}
    summary_json_metrics: Dict[str, float] = {}
    for m in METRICS:
        vals = np.asarray([r[m] for r in fold_metric_rows], dtype=np.float64)
        summary_row[f"{m}_mean"] = float(vals.mean())
        summary_row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary_json_metrics[f"{m}_mean"] = summary_row[f"{m}_mean"]
        summary_json_metrics[f"{m}_std"] = summary_row[f"{m}_std"]

    # write outputs
    fold_metrics_path = os.path.join(args.out_dir, "fold_metrics.csv")
    summary_csv_path = os.path.join(args.out_dir, "cv_summary.csv")
    summary_json_path = os.path.join(args.out_dir, "cv_summary.json")

    write_csv(fold_metrics_path,
              ["fold", "system", "n_queries_evaluated"] + list(METRICS),
              fold_metric_rows)
    write_csv(summary_csv_path,
              ["system", "n_folds"] + [f"{m}_mean" for m in METRICS] + [f"{m}_std" for m in METRICS],
              [summary_row])

    # ── Paired tests across all systems (if --saved-fold-metrics provided) ──
    pairwise_rows: List[Dict[str, Any]] = []
    combined_path: Optional[str] = None
    pairwise_path: Optional[str] = None
    if args.saved_fold_metrics:
        print("\n[5/4] Computing paired fold-level tests vs saved fold_metrics.csv")
        new_long = pd.DataFrame([
            {"fold": int(r["fold"]), "system": r["system"], **{m: float(r[m]) for m in METRICS}}
            for r in fold_metric_rows
        ])
        saved_long = load_saved_fold_metrics(args.saved_fold_metrics)
        combined = pd.concat([saved_long, new_long], ignore_index=True)

        # sanity check: every system should have one row per fold
        expected_folds = sorted(new_long["fold"].unique().tolist())
        for sys_name in combined["system"].unique():
            present_folds = sorted(combined[combined["system"] == sys_name]["fold"].unique().tolist())
            if present_folds != expected_folds:
                print(f"  WARNING: system {sys_name!r} folds {present_folds} != this run's folds {expected_folds}; "
                      f"that system will be paired only on the intersection.")

        combined_path = os.path.join(args.out_dir, "fold_metrics_combined.csv")
        combined.sort_values(["fold", "system"]).to_csv(combined_path, index=False)
        print(f"  wrote {combined_path}")

        systems_present = sorted(combined["system"].unique().tolist())
        for m in METRICS:
            pvt = combined.pivot(index="fold", columns="system", values=m)
            for a, b in combinations(systems_present, 2):
                aligned = pvt[[a, b]].dropna()
                if len(aligned) < 2:
                    continue
                row = {"metric": m, "system_A": a, "system_B": b,
                       **paired_fold_test(aligned[a].to_numpy(dtype=float),
                                          aligned[b].to_numpy(dtype=float))}
                pairwise_rows.append(row)

        # Holm correction per metric and across all comparisons
        for m in METRICS:
            idx = [i for i, r in enumerate(pairwise_rows) if r["metric"] == m]
            if idx:
                adj = holm([pairwise_rows[i]["p_ttest"] if not math.isnan(pairwise_rows[i]["p_ttest"]) else 1.0
                            for i in idx])
                for j, i in enumerate(idx):
                    pairwise_rows[i]["p_ttest_holm_per_metric"] = adj[j]
        if pairwise_rows:
            adj = holm([r["p_ttest"] if not math.isnan(r["p_ttest"]) else 1.0 for r in pairwise_rows])
            for i, p in enumerate(adj):
                pairwise_rows[i]["p_ttest_holm_global"] = p

        if pairwise_rows:
            pairwise_path = os.path.join(args.out_dir, "pairwise_significance.csv")
            fields = ["metric", "system_A", "system_B", "n_folds",
                      "mean_A", "mean_B", "mean_diff", "std_diff",
                      "ci_low_95_t", "ci_high_95_t",
                      "t_statistic", "p_ttest",
                      "p_ttest_holm_per_metric", "p_ttest_holm_global",
                      "wilcoxon_statistic", "p_wilcoxon"]
            write_csv(pairwise_path, fields, pairwise_rows)

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "analysis_type": (
                "true k-fold CV of BM25 using the ModernBERT-selected pipeline; "
                "evaluated on the SAME folds as cv_compare_bm25_modernbert(bestBM25Pipeline).py "
                "and cv_eval_fixed_modernbert_hybrid(bestModernBERTPipeline).py"
            ),
            "k_folds": args.k_folds,
            "seed": args.seed,
            "max_queries": args.max_queries,
            "fold_construction": (
                "KFold(n_splits=k_folds, shuffle=True, random_state=seed) over train+test queries "
                "(qid scheme {split_name}_{query_id}). Validation queries are excluded from the outer "
                "eval pool, exactly like the other CV scripts. BM25 has no training; nothing else uses "
                "labels."
            ),
            "system": "bm25_modernbert_pipeline",
            "pipeline_config": {
                "pipeline_id": PIPELINE_CONFIG["pipeline_id"],
                "fields": list(PIPELINE_CONFIG["fields"]),
                "preprocessing": PIPELINE_CONFIG["preprocessing"],
                "k1": args.k1, "b": args.b, "epsilon": args.epsilon,
                "idf_fitting": (
                    "For each fold, BM25 IDF is fit on the outer held-out fold's candidate products. "
                    "No relevance labels are used; IDF uses only product text. Robertson IDF with "
                    "epsilon-floored strictly negative IDF."
                ),
            },
            "gain_mapping": (
                "official ESCI / KDD Cup 2022 Task 1 graded gains "
                "(Exact=1.0, Substitute=0.1, Complement=0.01, Irrelevant=0.0)."
            ),
            "evaluation_filtering": (
                "Query groups with fewer than 2 candidates or with sum(graded_gains) == 0 are skipped, "
                "matching the other CV scripts."
            ),
            "number_of_cv_queries_train_test": len(cv_qids),
            "number_of_validation_queries_excluded": len(val_qids),
            "metrics": summary_json_metrics,
            "paired_fold_level_tests": (
                None if not args.saved_fold_metrics else {
                    "saved_fold_metrics_path": args.saved_fold_metrics,
                    "combined_fold_metrics_file": combined_path,
                    "pairwise_significance_file": pairwise_path,
                    "statistical_unit": "fold",
                    "n_folds": args.k_folds,
                    "tests_reported": ["paired t-test", "Wilcoxon signed-rank"],
                    "confidence_interval": "t-distribution-based 95% CI on the mean of paired fold differences",
                    "multiple_testing_correction": "Holm-Bonferroni on p_ttest, per-metric and globally",
                    "caveat": (
                        f"Only {args.k_folds} paired observations per comparison. With k_folds = 5, "
                        "two-sided paired permutation has 2^5 = 32 sign patterns so the smallest "
                        "possible p_perm is 2/32 = 0.0625 - which is why we report t-test and Wilcoxon "
                        "and treat them as descriptive rather than confirmatory. Query-level tests are "
                        "the strong version; these fold-level tests measure split-to-split stability."
                    ),
                }
            ),
        }, f, indent=2, allow_nan=False)
    print(f"  wrote {summary_json_path}")

    print("\n" + "=" * 88)
    print(" BM25 (ModernBERT-selected pipeline) - per-fold graded nDCG")
    print("=" * 88)
    print(f"{'fold':>4}  {'n':>6}  {'nDCG@10':>10}  {'nDCG@20':>10}  {'nDCG@All':>10}")
    for r in fold_metric_rows:
        print(f"{r['fold']:>4}  {r['n_queries_evaluated']:>6}  "
              f"{r['graded_nDCG@10']:>10.4f}  {r['graded_nDCG@20']:>10.4f}  {r['graded_nDCG@All']:>10.4f}")
    print("-" * 88)
    print(f"{'mean':>4}  {'':>6}  "
          f"{summary_row['graded_nDCG@10_mean']:>10.4f}  "
          f"{summary_row['graded_nDCG@20_mean']:>10.4f}  "
          f"{summary_row['graded_nDCG@All_mean']:>10.4f}")
    print(f"{'std':>4}  {'':>6}  "
          f"{summary_row['graded_nDCG@10_std']:>10.4f}  "
          f"{summary_row['graded_nDCG@20_std']:>10.4f}  "
          f"{summary_row['graded_nDCG@All_std']:>10.4f}")
    print("=" * 88)

    if pairwise_rows:
        print("\n" + "=" * 110)
        print(f" Pairwise fold-level paired tests on graded nDCG@All (n_folds = {args.k_folds})")
        print("=" * 110)
        print(f"{'system_A':<28}  {'system_B':<28}  {'mean_diff':>10}  "
              f"{'95% CI':>22}  {'p_ttest':>10}  {'p_holm/metric':>14}")
        for r in pairwise_rows:
            if r["metric"] != "graded_nDCG@All":
                continue
            ci = f"[{r['ci_low_95_t']:+.4f}, {r['ci_high_95_t']:+.4f}]"
            print(f"{r['system_A']:<28}  {r['system_B']:<28}  {r['mean_diff']:>+10.4f}  "
                  f"{ci:>22}  {r['p_ttest']:>10.4g}  "
                  f"{r.get('p_ttest_holm_per_metric', float('nan')):>14.4g}")
        print(f"NOTE: n_folds = {args.k_folds}. Treat fold-level p-values as descriptive of split-to-split stability,")
        print(f"      not as a strong significance claim. The strong test is query-level.")
        print("=" * 110)

    print(f"\nWrote outputs to {args.out_dir}/")


if __name__ == "__main__":
    main()
