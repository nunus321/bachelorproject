"""
BM25 grid runner for the Amazon ESCI Shopping Queries dataset.

Selects the best preprocessing pipeline on validation.parquet by graded
nDCG@10/@20/@All (official ESCI gains), then re-evaluates each unique best
config on the held-out test.parquet. Uses the same splits as the ModernBERT
scripts so the comparison is clean.

Each config is a three-stage pipeline: pre-tokenization steps (lowercase,
ascii_fold, units, attrs, hyphen_punct, any order) -> tokenization ->
post-tokenization steps (stopwords, stem, lemma; stem and lemma never both).
Configs are grouped by number of active steps and stratified-sampled
(--k-per-group). All 31 non-empty subsets of {title, description,
bullet_points, brand, color} are tested per config.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations, permutations
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score as sklearn_ndcg_score
from tqdm import tqdm

from text_preproc import (
    BASIC_TOKEN_RE as _BASIC_TOKEN_RE,
    HYPHEN_TOKEN_RE as _HYPHEN_TOKEN_RE,
    PUNCT_RE as _PUNCT_RE,
    MULTI_DASH_RE as _MULTI_DASH_RE,
    STEMMER,
    STOP_WORDS,
    LEMMATIZER,
    GRADED_GAINS,
    BINARY_GAINS,
    clean_text,
    ascii_fold as _ascii_fold,
    normalize_units as _normalize_units,
    normalize_attrs as _normalize_attrs,
)

# logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bm25_mc_grid")

# ESCI product-side text fields.
PRODUCT_FIELDS: List[Tuple[str, str]] = [
    ("title", "product_title"),
    ("description", "product_description"),
    ("bullet_points", "product_bullet_point"),
    ("brand", "product_brand"),
    ("color", "product_color"),
]
ALL_FIELD_ALIASES: List[str] = [alias for alias, _ in PRODUCT_FIELDS]


@dataclass(frozen=True)
class PreprocConfig:
    pid: str  # unique identifier like "C0042"
    name: str  # readable pipeline description

    lowercase: bool = False
    ascii_fold: bool = False
    hyphen_punct_norm: bool = False
    normalize_units: bool = False
    normalize_attrs: bool = False
    remove_stopwords: bool = False
    normalize_terms: str = "none"  # "none", "stem", or "lemma"

    pre_tok_order: Tuple[str, ...] = ()   # execution order of active pre-tok steps
    post_tok_order: Tuple[str, ...] = ()  # execution order of active post-tok steps

    n_active_steps: int = 0  # total number of active preprocessing steps




def preprocess_and_tokenize(
    text: str,
    cfg: PreprocConfig,
) -> List[str]:
    """Three-stage pipeline: pre-tok -> tokenize -> post-tok."""
    text = clean_text(text)

    # ── Stage 1: Pre-tokenization (string operations) ─────────────────
    for step in cfg.pre_tok_order:
        if step == "lowercase":
            text = text.lower()
        elif step == "ascii_fold":
            text = _ascii_fold(text)
        elif step == "units":
            text = _normalize_units(text)
        elif step == "attrs":
            text = _normalize_attrs(text)
        elif step == "hyphen_punct":
            text = _MULTI_DASH_RE.sub(" ", text)
            text = _PUNCT_RE.sub(" ", text)

    # ── Stage 2: Tokenization ─────────────────────────────────────────
    if cfg.hyphen_punct_norm:
        tokens = _BASIC_TOKEN_RE.findall(text)
    else:
        tokens = _HYPHEN_TOKEN_RE.findall(text)

    # ── Stage 3: Post-tokenization (token operations) ─────────────────
    for step in cfg.post_tok_order:
        if step == "stopwords":
            # Case-insensitive stopword check so that effectiveness does
            # not silently depend on whether lowercase was active.
            tokens = [t for t in tokens if t.lower() not in STOP_WORDS]
        elif step == "stem":
            tokens = [STEMMER.stem(t) for t in tokens]
        elif step == "lemma":
            tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    return tokens


# preprocessing configuration generation

# The preprocessing steps (for display / canonical ordering).
ALL_STEP_NAMES: List[str] = [
    "lowercase",
    "ascii_fold",
    "units",
    "attrs",
    "hyphen_punct",
    "stopwords",
    "stem",
    "lemma",
]

# The pre-tokenization steps.
PRE_TOK_STEPS: Tuple[str, ...] = (
    "lowercase",
    "ascii_fold",
    "units",
    "attrs",
    "hyphen_punct",
)

# The 3 post-tokenization steps.
POST_TOK_STEPS: Tuple[str, ...] = ("stopwords", "stem", "lemma")


def _make_config_name(
    pre_tok_order: Tuple[str, ...],
    post_tok_order: Tuple[str, ...],
) -> str:
    """
    Build a readable pipeline name that reflects the exact step ordering.

    Format:
        pre1>pre2 | TOK | post1>post2

    Examples:
        lowercase>ascii_fold | TOK | stopwords>stem
        TOK | stopwords             (no pre-tok steps)
        lowercase | TOK             (no post-tok steps)
        TOK                         (tokenize only)
    """
    pre_part = ">".join(pre_tok_order) if pre_tok_order else ""
    post_part = ">".join(post_tok_order) if post_tok_order else ""

    if pre_part and post_part:
        return f"{pre_part} | TOK | {post_part}"
    elif pre_part:
        return f"{pre_part} | TOK"
    elif post_part:
        return f"TOK | {post_part}"
    else:
        return "TOK"


def _make_preproc_config(
    pre_tok_order: Tuple[str, ...],
    post_tok_order: Tuple[str, ...],
    pid: str,
) -> PreprocConfig:
    """Build a PreprocConfig from the ordered pre-tok and post-tok tuples."""
    pre_set = set(pre_tok_order)
    post_set = set(post_tok_order)

    normalize_terms = "none"
    if "stem" in post_set:
        normalize_terms = "stem"
    elif "lemma" in post_set:
        normalize_terms = "lemma"

    return PreprocConfig(
        pid=pid,
        name=_make_config_name(pre_tok_order, post_tok_order),
        lowercase="lowercase" in pre_set,
        ascii_fold="ascii_fold" in pre_set,
        hyphen_punct_norm="hyphen_punct" in pre_set,
        normalize_units="units" in pre_set,
        normalize_attrs="attrs" in pre_set,
        remove_stopwords="stopwords" in post_set,
        normalize_terms=normalize_terms,
        pre_tok_order=pre_tok_order,
        post_tok_order=post_tok_order,
        n_active_steps=len(pre_tok_order) + len(post_tok_order),
    )


# structured search space generation

# Return type for generate_configs: configs, total universe size, group summary
ConfigGenResult = Tuple[
    List[Tuple[PreprocConfig, str]],  # (config, source_label) pairs
    int,                              # total_universe (full space size)
    str,                              # group_summary (human-readable)
]


def generate_configs(
    k_per_group: int,
    rng: np.random.RandomState,
) -> ConfigGenResult:
    """
    Enumerate all valid (pre_tok_order, post_tok_order) pairs, group by number
    of active steps, and stratified-sample k per group.

    Returns:
        configs: list of (PreprocConfig, source_label) tuples
        total_universe: total number of valid configs in the full space
        group_summary: human-readable breakdown of groups
    """
    # ── Build all valid post-tok orderings ────────────────────────────
    valid_post_tok: List[Tuple[str, ...]] = []
    for r in range(0, len(POST_TOK_STEPS) + 1):
        for combo in combinations(POST_TOK_STEPS, r):
            if "stem" in combo and "lemma" in combo:
                continue
            for perm in permutations(combo):
                valid_post_tok.append(perm)

    # ── Enumerate all valid (pre_tok_order, post_tok_order) pairs ─────
    groups: Dict[int, List[Tuple[Tuple[str, ...], Tuple[str, ...]]]] = defaultdict(list)

    for pre_r in range(0, len(PRE_TOK_STEPS) + 1):
        for pre_combo in combinations(PRE_TOK_STEPS, pre_r):
            for pre_perm in permutations(pre_combo):
                for post_perm in valid_post_tok:
                    n_active = len(pre_perm) + len(post_perm)
                    groups[n_active].append((pre_perm, post_perm))

    # ── Stratified sampling: min(group_size, k) from each group ───────
    selected: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
    summary_lines: List[str] = []
    total_universe = 0
    total_sampled = 0

    for n_steps in sorted(groups):
        group = groups[n_steps]
        total_universe += len(group)

        if len(group) <= k_per_group:
            selected.extend(group)
            total_sampled += len(group)
            summary_lines.append(
                f" {n_steps} active steps: {len(group):>6d} configs -> test all {len(group)}"
            )
        else:
            idx = rng.choice(len(group), size=k_per_group, replace=False)
            selected.extend(group[i] for i in sorted(idx))
            total_sampled += k_per_group
            summary_lines.append(
                f" {n_steps} active steps: {len(group):>6d} configs -> sample {k_per_group}"
            )

    group_summary = "\n".join(summary_lines)
    log.info(
        "Structured space: %d total valid configs, %d sampled across %d groups:\n%s",
        total_universe,
        total_sampled,
        len(groups),
        group_summary,
    )

    # ── Build PreprocConfig objects ───────────────────────────────────
    configs: List[Tuple[PreprocConfig, str]] = []
    for i, (pre_ord, post_ord) in enumerate(selected):
        cfg = _make_preproc_config(pre_ord, post_ord, f"C{i:04d}")
        configs.append((cfg, "structured"))

    return configs, total_universe, group_summary


# BM25

class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon

        self._N: int = 0
        self._avgdl: float = 0.0
        self._idf: Dict[str, float] = {}
        self._avg_idf: float = 0.0
        self._tf: Dict[str, Dict[str, int]] = {}
        self._dl: Dict[str, int] = {}

    def fit(self, corpus: Dict[str, List[str]]) -> "BM25":
        self._N = len(corpus)
        total_dl = 0
        df: Dict[str, int] = defaultdict(int)

        for iid, tokens in corpus.items():
            self._dl[iid] = len(tokens)
            total_dl += len(tokens)

            tf: Dict[str, int] = defaultdict(int)
            for t in tokens:
                tf[t] += 1
            self._tf[iid] = dict(tf)

            for w in set(tokens):
                df[w] += 1

        self._avgdl = total_dl / self._N if self._N else 1.0
        self._idf = {
            w: math.log((self._N - n + 0.5) / (n + 0.5))
            for w, n in df.items()
        }
        self._avg_idf = (
            sum(self._idf.values()) / len(self._idf)
            if self._idf else 0.0
        )
        return self

    def score(self, query_tokens: Sequence[str], item_id: str) -> float:
        tf = self._tf.get(item_id)
        if tf is None:
            return 0.0

        dl = self._dl[item_id]
        s = 0.0

        for w in query_tokens:
            f = tf.get(w, 0)
            if f == 0:
                continue

            idf = self._idf.get(w, 0.0)
            if idf < 0:
                idf = self.epsilon * self._avg_idf

            s += (
                idf
                * f
                * (self.k1 + 1)
                / (f + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
            )

        return s

    def rank_candidates(
        self,
        query_tokens: Sequence[str],
        candidate_ids: Sequence[str],
    ) -> List[Tuple[str, float]]:
        scored = [(iid, self.score(query_tokens, iid)) for iid in candidate_ids]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored


# Evaluation metrics

def mrr_at_k(
    ranked_gains: Sequence[float],
    k: int,
    threshold: float = 1.0,
) -> float:
    for i, g in enumerate(ranked_gains[:k]):
        if g > 0:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(
    ranked_gains: Sequence[float],
    all_gains: Sequence[float],
    k: int,
    threshold: float = 1.0,
) -> float:
    n_rel = sum(1 for g in all_gains if g > 0)
    if n_rel == 0:
        return 0.0
    return sum(1 for g in ranked_gains[:k] if g > 0) / n_rel


def ap_at_k(
    ranked_gains: Sequence[float],
    all_gains: Sequence[float],
    k: int,
    threshold: float = 1.0,
) -> float:
    hits = 0
    prec_sum = 0.0

    for i, g in enumerate(ranked_gains[:k]):
        if g > 0:
            hits += 1
            prec_sum += hits / (i + 1)

    n_rel = sum(1 for g in all_gains if g > 0)
    return prec_sum / n_rel if n_rel > 0 else 0.0


# multi-cutoff evaluation

def evaluate_configuration(
    *,
    bm25: BM25,
    queries: Dict[str, Any],
    query_tokens_cache: Dict[int, List[str]],
) -> Dict[str, Any]:
    """Compute nDCG at @10, @20, @All and MRR/Recall/MAP at @10."""
    g_ndcg: Dict[str, List[float]] = {"10": [], "20": [], "All": []}
    b_ndcg: Dict[str, List[float]] = {"10": [], "20": [], "All": []}
    g_mrr: List[float] = []
    b_mrr: List[float] = []
    g_recall: List[float] = []
    b_recall: List[float] = []
    g_map: List[float] = []
    b_map: List[float] = []

    has_labels = False
    skipped_lt2_candidates = 0
    skipped_no_positive_labels = 0

    for qid in sorted(queries):
        qg = queries[qid]
        q_tokens = query_tokens_cache[qid]
        cand_ids = [c["product_id"] for c in qg["candidates"]]
        if len(cand_ids) < 2:
            skipped_lt2_candidates += 1
            continue
        label_of = {c["product_id"]: c["label"] for c in qg["candidates"]}

        ranked = bm25.rank_candidates(q_tokens, cand_ids)
        score_of = {pid: float(score) for pid, score in ranked}
        labels = [label_of.get(pid, "") for pid, _ in ranked]

        g_ranked = [float(GRADED_GAINS.get(l, 0)) for l in labels]
        b_ranked = [float(BINARY_GAINS.get(l, 0)) for l in labels]

        all_labels = [label_of.get(pid, "") for pid in cand_ids]
        g_all = [float(GRADED_GAINS.get(l, 0)) for l in all_labels]
        b_all = [float(BINARY_GAINS.get(l, 0)) for l in all_labels]

        # Match ModernBERT nDCG evaluation:
        # use y_true/y_score in candidate-list order and skip all-zero labels.
        y_true_g = np.asarray([g_all], dtype=float)
        y_true_b = np.asarray([b_all], dtype=float)
        y_score = np.asarray([[score_of.get(pid, 0.0) for pid in cand_ids]], dtype=float)

        if y_true_g.sum() == 0:
            skipped_no_positive_labels += 1
            continue

        has_labels = True

        # nDCG at the three cutoffs
        for k in (10, 20):
            g_ndcg[str(k)].append(float(sklearn_ndcg_score(y_true_g, y_score, k=k)))
            b_ndcg[str(k)].append(float(sklearn_ndcg_score(y_true_b, y_score, k=k)))

        g_ndcg["All"].append(float(sklearn_ndcg_score(y_true_g, y_score)))
        b_ndcg["All"].append(float(sklearn_ndcg_score(y_true_b, y_score)))

        # MRR, Recall, MAP at @10
        g_mrr.append(mrr_at_k(g_ranked, 10))
        b_mrr.append(mrr_at_k(b_ranked, 10))
        g_recall.append(recall_at_k(g_ranked, g_all, 10))
        b_recall.append(recall_at_k(b_ranked, b_all, 10))
        g_map.append(ap_at_k(g_ranked, g_all, 10))
        b_map.append(ap_at_k(b_ranked, b_all, 10))

    out: Dict[str, Any] = {
        "n_queries_evaluated": len(g_ndcg["10"]),
        "has_labels": has_labels,
        "n_queries_skipped_lt2_candidates": skipped_lt2_candidates,
        "n_queries_skipped_no_positive_labels": skipped_no_positive_labels,
    }

    if has_labels:
        for k_label in ("10", "20", "All"):
            out[f"graded_nDCG@{k_label}"] = float(np.mean(g_ndcg[k_label]))
            out[f"binary_nDCG@{k_label}"] = float(np.mean(b_ndcg[k_label]))

        out["graded_MRR@10"] = float(np.mean(g_mrr))
        out["binary_MRR@10"] = float(np.mean(b_mrr))
        out["graded_Recall@10"] = float(np.mean(g_recall))
        out["binary_Recall@10"] = float(np.mean(b_recall))
        out["graded_MAP@10"] = float(np.mean(g_map))
        out["binary_MAP@10"] = float(np.mean(b_map))

    return out


# Data loading (parquet splits matching the ModernBERT pipeline)

QueryGroup = Dict[str, Any]


def load_parquet_split(
    path: str,
) -> Tuple[Dict[str, Dict[str, str]], Dict[int, QueryGroup]]:
    """Load one ESCI parquet split into (items_raw, queries) format.

    items_raw : product_id -> {col: cleaned_text}
    queries   : query_id   -> {"query": str, "candidates": [{product_id, label}, ...]}
    """
    log.info("Loading parquet split: %s", path)
    df = pd.read_parquet(path)

    items_raw: Dict[str, Dict[str, str]] = {}
    queries: Dict[int, QueryGroup] = {}

    for r in df.itertuples(index=False):
        pid = str(r.product_id)
        if pid not in items_raw:
            items_raw[pid] = {
                col: clean_text(getattr(r, col, ""))
                for _, col in PRODUCT_FIELDS
            }
        qid = int(r.query_id)
        if qid not in queries:
            queries[qid] = {"query": clean_text(r.query), "candidates": []}
        queries[qid]["candidates"].append(
            {"product_id": pid, "label": str(r.esci_label)}
        )

    total_cands = sum(len(q["candidates"]) for q in queries.values())
    log.info(
        "  %d queries, %d unique products, %d candidate rows",
        len(queries), len(items_raw), total_cands,
    )
    return items_raw, queries


# Grid helpers

def enumerate_field_subsets(
    field_aliases: Sequence[str],
) -> List[Tuple[str, ...]]:
    subsets: List[Tuple[str, ...]] = []
    for r in range(1, len(field_aliases) + 1):
        subsets.extend(combinations(field_aliases, r))
    return subsets


def build_field_token_cache(
    items_raw: Dict[str, Dict[str, str]],
    cfg: PreprocConfig,
) -> Dict[str, Dict[str, List[str]]]:
    field_tokens: Dict[str, Dict[str, List[str]]] = {
        alias: {} for alias in ALL_FIELD_ALIASES
    }

    for iid, cols in tqdm(items_raw.items(), desc=f"Tokenizing fields - {cfg.pid}"):
        for alias, col in PRODUCT_FIELDS:
            field_tokens[alias][iid] = preprocess_and_tokenize(
                cols.get(col, ""),
                cfg,
            )

    return field_tokens


def build_corpus_from_subset(
    items_raw: Dict[str, Dict[str, str]],
    field_tokens: Dict[str, Dict[str, List[str]]],
    subset: Sequence[str],
) -> Dict[str, List[str]]:
    corpus: Dict[str, List[str]] = {}

    for iid in items_raw:
        toks: List[str] = []
        for alias in subset:
            toks.extend(field_tokens[alias][iid])
        corpus[iid] = toks

    return corpus


def build_query_token_cache(
    queries: Dict[int, QueryGroup],
    cfg: PreprocConfig,
) -> Dict[int, List[str]]:
    return {
        qid: preprocess_and_tokenize(qg["query"], cfg)
        for qid, qg in queries.items()
    }


def evaluate_one_config(
    items_raw: Dict[str, Dict[str, str]],
    queries: Dict[int, QueryGroup],
    cfg: PreprocConfig,
    subset: Sequence[str],
    k1: float,
    b: float,
    epsilon: float,
) -> Dict[str, Any]:
    """Tokenize, build corpus, fit BM25, and evaluate one (cfg, subset) pair."""
    field_tokens = build_field_token_cache(items_raw, cfg)
    qtok = build_query_token_cache(queries, cfg)
    corpus = build_corpus_from_subset(items_raw, field_tokens, subset)
    bm25 = BM25(k1=k1, b=b, epsilon=epsilon).fit(corpus)
    return evaluate_configuration(
        bm25=bm25, queries=queries, query_tokens_cache=qtok,
    )


def save_best_rankings(
    out_dir: str,
    config_id: str,
    bm25: BM25,
    queries: Dict[int, QueryGroup],
    query_tokens_cache: Dict[int, List[str]],
    items_raw: Dict[str, Dict[str, str]],
    topk: int,
) -> None:
    """Write per-query top-k BM25 rankings (with labels/gains/title/brand) for one config."""
    path = os.path.join(out_dir, f"bm25_rankings_test_{config_id}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "query_id", "query", "product_id", "rank", "bm25_score",
            "esci_label", "graded_gain", "title", "brand",
        ])
        w.writeheader()
        for qid in tqdm(sorted(queries), desc=f"Saving rankings - {config_id}"):
            qg = queries[qid]
            cand_ids = [c["product_id"] for c in qg["candidates"]]
            label_of = {c["product_id"]: c["label"] for c in qg["candidates"]}
            ranked = bm25.rank_candidates(query_tokens_cache[qid], cand_ids)
            for rank, (pid, sc) in enumerate(ranked[:topk], start=1):
                lbl = label_of.get(pid, "")
                fields = items_raw.get(pid, {})
                w.writerow({
                    "query_id": qid,
                    "query": qg["query"],
                    "product_id": pid,
                    "rank": rank,
                    "bm25_score": f"{sc:.6f}",
                    "esci_label": lbl,
                    "graded_gain": GRADED_GAINS.get(lbl, 0),
                    "title": fields.get("title", ""),
                    "brand": fields.get("brand", ""),
                })
    log.info("Saved rankings -> %s", path)


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "BM25 grid runner for Amazon ESCI: structured three-stage "
            "preprocessing search, selected on validation.parquet and "
            "evaluated on test.parquet (same splits as the ModernBERT pipeline)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("Data")
    g.add_argument("--parquet-dir", default="./data/esci_english_splits")

    g = p.add_argument_group("Directories")
    g.add_argument("--out-dir", default="./runs/bm25_mc_grid")

    g = p.add_argument_group("BM25 hyper-parameters")
    g.add_argument("--k1", type=float, default=1.5)
    g.add_argument("--b", type=float, default=0.75)
    g.add_argument("--epsilon", type=float, default=0.25)

    g = p.add_argument_group("Search strategy")
    g.add_argument(
        "--k-per-group",
        type=int,
        default=20,
        help="Max configs to sample per step-count group",
    )

    g = p.add_argument_group("Qualitative ranking output")
    g.add_argument(
        "--save-best-rankings",
        action="store_true",
        help="Save per-query BM25 rankings for the best configs on test (qualitative analysis only).",
    )
    g.add_argument("--topk", type=int, default=40, help="Rows per query saved when --save-best-rankings is set.")

    g = p.add_argument_group("Misc")
    g.add_argument("--seed", type=int, default=42)

    return p.parse_args()


# Printing helper for best-config blocks

def _print_best(label: str, val_row: Dict[str, Any], test_metrics: Dict[str, Any]) -> None:
    """Print one best-config block (validation + test) to stdout."""
    pre_str = val_row.get("pre_tok_order_str", "-")
    post_str = val_row.get("post_tok_order_str", "-")

    print(f"\n{'─' * 70}")
    print(f" Best by {label}")
    print(f"{'─' * 70}")
    print(f" config_id      : {val_row['config_id']}")
    print(f" fields         : {val_row['fields']}")
    print(f" pipeline       : {val_row['preproc_name']}")
    print(f" active steps   : {val_row.get('n_active_steps', '?')}")
    print(f" pre-tok order  : {pre_str}")
    print(f" post-tok order : {post_str}")

    print("\n VALIDATION metrics (used for selection):")
    for k in ("graded_nDCG@10", "graded_nDCG@20", "graded_nDCG@All",
              "binary_nDCG@10", "binary_nDCG@20", "binary_nDCG@All"):
        if k in val_row:
            print(f"   {k:22s}: {float(val_row[k]):.6f}")
    for k in ("graded_MRR@10", "graded_Recall@10", "graded_MAP@10",
              "binary_MRR@10", "binary_Recall@10", "binary_MAP@10"):
        if k in val_row:
            print(f"   {k:22s}: {float(val_row[k]):.6f}")

    print("\n TEST metrics (held out, final comparison):")
    for k in ("graded_nDCG@10", "graded_nDCG@20", "graded_nDCG@All",
              "binary_nDCG@10", "binary_nDCG@20", "binary_nDCG@All"):
        if k in test_metrics:
            print(f"   {k:22s}: {float(test_metrics[k]):.6f}")
    for k in ("graded_MRR@10", "graded_Recall@10", "graded_MAP@10",
              "binary_MRR@10", "binary_Recall@10", "binary_MAP@10"):
        if k in test_metrics:
            print(f"   {k:22s}: {float(test_metrics[k]):.6f}")


# Main pipeline

def main() -> None:
    args = parse_args()
    rng = np.random.RandomState(args.seed)

    # ── Build preprocessing config list ───────────────────────────────
    all_preproc_configs, total_universe, _ = generate_configs(
        args.k_per_group,
        rng,
    )
    field_subsets = enumerate_field_subsets(ALL_FIELD_ALIASES)
    n_preproc = len(all_preproc_configs)
    n_fields = len(field_subsets)
    total_evals = n_preproc * n_fields

    log.info(
        "Grid: %d preproc configs (from %d total) x %d field subsets = %d evaluations",
        n_preproc,
        total_universe,
        n_fields,
        total_evals,
    )

    # ── Load validation split for the grid search ─────────────────────
    val_path = os.path.join(args.parquet_dir, "validation.parquet")
    if not os.path.isfile(val_path):
        raise FileNotFoundError(
            f"Missing {val_path} — run build_esci_english_splits.py first."
        )
    val_items, val_queries = load_parquet_split(val_path)

    # ── Main grid loop (on validation) ────────────────────────────────
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "grid_metrics_validation.csv")
    summary_rows: List[Dict[str, Any]] = []

    eval_counter = 0

    for cfg, source in all_preproc_configs:
        # Tokenize fields and queries once per preprocessing config
        field_tokens = build_field_token_cache(val_items, cfg)
        query_tokens_cache = build_query_token_cache(val_queries, cfg)

        for subset_idx, subset in enumerate(field_subsets, start=1):
            eval_counter += 1
            field_id = f"F{subset_idx:02d}"
            config_id = f"{field_id}_{cfg.pid}"
            field_name = "+".join(subset)

            if eval_counter % 50 == 0 or eval_counter == 1:
                log.info(
                    "[%d/%d] %s - %s - %s",
                    eval_counter,
                    total_evals,
                    config_id,
                    field_name,
                    cfg.name,
                )

            corpus = build_corpus_from_subset(val_items, field_tokens, subset)
            bm25 = BM25(k1=args.k1, b=args.b, epsilon=args.epsilon).fit(corpus)

            metrics = evaluate_configuration(
                bm25=bm25,
                queries=val_queries,
                query_tokens_cache=query_tokens_cache,
            )

            # Readable order strings for the CSV
            pre_tok_str = ">".join(cfg.pre_tok_order) if cfg.pre_tok_order else "-"
            post_tok_str = ">".join(cfg.post_tok_order) if cfg.post_tok_order else "-"

            row: Dict[str, Any] = {
                "config_id": config_id,
                "field_id": field_id,
                "fields": field_name,
                "field_count": len(subset),
                "preproc_id": cfg.pid,
                "preproc_name": cfg.name,
                "n_active_steps": cfg.n_active_steps,
                "source": source,
                "pre_tok_order_str": pre_tok_str,
                "post_tok_order_str": post_tok_str,
                "split": "validation",
                "k1": args.k1,
                "b": args.b,
                "epsilon": args.epsilon,
            }

            # Add all PreprocConfig fields except the order tuples
            # (already included as readable strings above)
            cfg_dict = asdict(cfg)
            cfg_dict.pop("pre_tok_order", None)
            cfg_dict.pop("post_tok_order", None)

            row.update(cfg_dict)
            row.update(metrics)
            summary_rows.append(row)

        del field_tokens
        del query_tokens_cache

    if not summary_rows:
        raise RuntimeError("No grid results were produced.")

    # ── Write validation grid summary CSV ─────────────────────────────
    fieldnames: List[str] = []
    for row in summary_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    log.info("Saved validation grid summary -> %s", summary_path)

    # ── Select best config for each of the three nDCG cutoffs ─────────
    eligible = [
        r for r in summary_rows
        if r.get("has_labels") and r.get("graded_nDCG@10") is not None
    ]
    if not eligible:
        raise RuntimeError(
            "No evaluated configurations had labels for metric selection."
        )

    selection_metrics = ("graded_nDCG@10", "graded_nDCG@20", "graded_nDCG@All")
    best_rows: Dict[str, Dict[str, Any]] = {}
    for metric in selection_metrics:
        # Tie-break by config_id (deterministic, no methodological bias)
        best_rows[metric] = max(
            eligible,
            key=lambda r, _k=metric: (float(r[_k]), r["config_id"]),
        )

    # Free validation memory before loading test
    del val_items, val_queries

    # ── Re-evaluate each unique best config on the held-out test split ─
    test_path = os.path.join(args.parquet_dir, "test.parquet")
    if not os.path.isfile(test_path):
        raise FileNotFoundError(
            f"Missing {test_path} — run build_esci_english_splits.py first."
        )
    test_items, test_queries = load_parquet_split(test_path)

    cfg_by_pid = {cfg.pid: cfg for cfg, _ in all_preproc_configs}
    test_metrics_by_cid: Dict[str, Dict[str, Any]] = {}

    for metric in selection_metrics:
        best_row = best_rows[metric]
        cid = best_row["config_id"]
        if cid in test_metrics_by_cid:
            log.info(
                "Best by %s == %s (already evaluated on test)", metric, cid,
            )
            continue
        cfg = cfg_by_pid[best_row["preproc_id"]]
        subset = tuple(best_row["fields"].split("+"))
        log.info(
            "Test eval: %s | fields=%s | %s",
            cid, best_row["fields"], cfg.name,
        )
        test_metrics_by_cid[cid] = evaluate_one_config(
            test_items, test_queries, cfg, subset,
            args.k1, args.b, args.epsilon,
        )

    # ── Save best-config JSONs (validation row + test metrics) ────────
    for metric in selection_metrics:
        best_row = best_rows[metric]
        cid = best_row["config_id"]
        safe_label = metric.replace("@", "").replace("graded_", "")
        json_path = os.path.join(
            args.out_dir, f"best_config_{safe_label}.json",
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "gain_mapping": (
                        "official ESCI / KDD Cup 2022 Task 1 graded gains "
                        "(Exact=1.0, Substitute=0.1, Complement=0.01, Irrelevant=0.0). "
                        "MRR/Recall/MAP treat any non-Irrelevant label as relevant; "
                        "binary_* metrics unchanged."
                    ),
                    "selected_by": metric,
                    "validation": best_row,
                    "test_metrics": test_metrics_by_cid[cid],
                },
                f,
                indent=2,
            )
        log.info("Saved best config (%s) -> %s", metric, json_path)

    # ── Print results ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" BM25 best configs: selected on validation, reported on test")
    print("=" * 70)
    for metric in selection_metrics:
        best_row = best_rows[metric]
        _print_best(metric, best_row, test_metrics_by_cid[best_row["config_id"]])
    print("\n" + "=" * 70 + "\n")

    # ── Optional: save per-query rankings for each unique best config (test) ─
    if args.save_best_rankings:
        saved = set()
        for metric in selection_metrics:
            best_row = best_rows[metric]
            cid = best_row["config_id"]
            if cid in saved:
                continue
            saved.add(cid)
            best_cfg = cfg_by_pid[best_row["preproc_id"]]
            best_subset = tuple(best_row["fields"].split("+"))
            field_tokens = build_field_token_cache(test_items, best_cfg)
            qtok = build_query_token_cache(test_queries, best_cfg)
            corpus = build_corpus_from_subset(test_items, field_tokens, best_subset)
            bm25 = BM25(k1=args.k1, b=args.b, epsilon=args.epsilon).fit(corpus)
            save_best_rankings(args.out_dir, cid, bm25, test_queries, qtok, test_items, args.topk)

    log.info("Grid search complete.")


if __name__ == "__main__":
    main()
