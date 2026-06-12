"""eval_wands_fixed_rerankers.py

Out-of-domain reranking test on the WANDS dataset. Every model is trained or
tuned on ESCI; nothing here touches WANDS labels for selection or tuning. For
each WANDS query we only rerank the products that already have labels in
WANDS - no retrieval.

Systems we score:
  1. random                            (mean over --n-random-runs)
  2. bm25_best_name_features           (the best ESCI BM25 pipeline)
  3. bm25_no_processing_name_features  (clean_text + tokenize, nothing else)
  4. modernbert_name_features          (the fine-tuned cross-encoder)
Optional:
  5. bm25_no_processing_name_description  (--include-name-description-bm25)
  6. hybrid_modernbert_bm25_best          (--hybrid-alpha; not tuned on WANDS)
  7. *_all_text_fields                    (--include-all-fields-ablation)

A few things worth knowing:
  - The main product text is product_name + product_features. WANDS has no
    brand or color field, and product_features is the closest thing to ESCI's
    attribute fields (it stores attribute:value pairs).
  - BM25 IDF is computed from the WANDS product texts. That uses no labels,
    so it is not a leakage concern.
  - nDCG is sklearn's tie-aware version, to match the ESCI scripts. MRR, MAP
    and Recall use a real sorted ranking with (-score, product_id) as the
    tie-break.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score as sklearn_ndcg_score

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from text_preproc import (
    BASIC_TOKEN_RE, MULTI_DASH_RE, PUNCT_RE,
    STEMMER, ascii_fold, clean_text, normalize_units,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("eval_wands")


# Gain mappings used for nDCG and the binary metrics.

WANDS_GRADED_GAINS: Dict[str, float] = {"Exact": 1.0, "Partial": 0.5, "Irrelevant": 0.0}
ESCI_STRICT_GAINS: Dict[str, float] = {"Exact": 1.0, "Partial": 0.1, "Irrelevant": 0.0}
BINARY_GAINS: Dict[str, int] = {"Exact": 1, "Partial": 1, "Irrelevant": 0}
EXACT_ONLY_BINARY: Dict[str, int] = {"Exact": 1, "Partial": 0, "Irrelevant": 0}
LABEL_PRIORITY: Dict[str, int] = {"Exact": 2, "Partial": 1, "Irrelevant": 0}
VALID_LABELS = set(WANDS_GRADED_GAINS)

MAIN_FIELDS_NAME_FEATURES = ("product_name", "product_features")
NAME_DESCRIPTION_FIELDS = ("product_name", "product_description")
ALL_TEXT_FIELDS = ("product_name", "product_class", "category_hierarchy",
                   "product_description", "product_features")


# Text preprocessing.

def preproc_best(text: str) -> List[str]:
    """The best ESCI pipeline: lowercase, hyphen/punct cleanup, unit normalisation,
    ascii-folding, tokenise, then Snowball stemming."""
    text = clean_text(text).lower()
    text = PUNCT_RE.sub(" ", MULTI_DASH_RE.sub(" ", text))
    text = normalize_units(text)
    text = ascii_fold(text)
    return [STEMMER.stem(t) for t in BASIC_TOKEN_RE.findall(text)]


def preproc_no_processing(text: str) -> List[str]:
    """Just clean_text and tokenise. Case-sensitive, no normalisation."""
    return BASIC_TOKEN_RE.findall(clean_text(text))


# BM25 (same Robertson IDF + epsilon floor as the rest of the codebase).

class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.tf: Dict[str, Dict[str, int]] = {}
        self.dl: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.avg_idf = 0.0
        self.avgdl = 1.0
        self.n_docs = 0

    def fit(self, corpus: Dict[str, List[str]]) -> "BM25":
        df: Dict[str, int] = defaultdict(int)
        total_dl = 0
        for pid, toks in corpus.items():
            counts: Dict[str, int] = defaultdict(int)
            for t in toks:
                counts[t] += 1
            self.tf[pid] = dict(counts)
            self.dl[pid] = len(toks)
            total_dl += len(toks)
            for w in counts:
                df[w] += 1
        self.n_docs = len(corpus)
        self.avgdl = total_dl / self.n_docs if self.n_docs else 1.0
        self.idf = {w: math.log((self.n_docs - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.avg_idf = float(np.mean(list(self.idf.values()))) if self.idf else 0.0
        return self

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


# MRR / MAP / Recall - computed from the sorted ranking.

def mrr_at_k(ranked_binary: Sequence[int], k: int) -> float:
    for i, b in enumerate(ranked_binary[:k]):
        if b > 0:
            return 1.0 / (i + 1)
    return 0.0


def map_at_k(ranked_binary: Sequence[int], all_binary: Sequence[int], k: int) -> float:
    n_rel = sum(all_binary)
    if n_rel == 0:
        return 0.0
    hits, prec_sum = 0, 0.0
    for i, b in enumerate(ranked_binary[:k]):
        if b > 0:
            hits += 1
            prec_sum += hits / (i + 1)
    return prec_sum / n_rel


def recall_at_k(ranked_binary: Sequence[int], all_binary: Sequence[int], k: Optional[int]) -> float:
    n_rel = sum(all_binary)
    if n_rel == 0:
        return 0.0
    items = ranked_binary[:k] if k is not None else ranked_binary
    return sum(items) / n_rel


# Loading the WANDS files.

def _read_table(path: str) -> pd.DataFrame:
    """The WANDS files are tab-separated but use a .csv extension, so try tab first."""
    for sep in ("\t", ","):
        df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        if df.shape[1] >= 3:
            log.info("  %s: %d rows, sep=%r, columns=%s",
                     os.path.basename(path), len(df), sep, list(df.columns))
            return df
    raise RuntimeError(f"Could not parse {path} as TSV or CSV.")


def load_wands(wands_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = {n: os.path.join(wands_dir, f"{n}.csv") for n in ("product", "query", "label")}
    for n, p in paths.items():
        if not os.path.isfile(p):
            raise SystemExit(f"Expected WANDS file not found: {p}")
    products = _read_table(paths["product"])
    queries = _read_table(paths["query"])
    labels = _read_table(paths["label"])
    for df, name, required in [
        (products, "product.csv", ["product_id", "product_name"]),
        (queries, "query.csv", ["query_id", "query"]),
        (labels, "label.csv", ["query_id", "product_id", "label"]),
    ]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise SystemExit(f"{name} missing required columns {missing}. "
                             f"Got: {list(df.columns)}")
    # Trim whitespace on labels in case the file has stray spaces.
    labels = labels.copy()
    labels["label"] = labels["label"].str.strip()
    return products, queries, labels


# Loading the trained ModernBERT. Try sentence-transformers first; if that
# fails, fall back to the plain HuggingFace classification model.

@dataclass
class ModernBERTReranker:
    backend: str
    predict: Callable[[List[List[str]]], np.ndarray]
    rule: str


def _to_1d_scores(raw: Any) -> np.ndarray:
    """Make sure the model output is a 1-D vector of scores."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2:
        log.warning("ModernBERT returned shape %s; falling back to column 0 as the score.",
                    arr.shape)
        arr = arr[:, 0]
    elif arr.ndim != 1:
        raise ValueError(f"Unexpected ModernBERT output shape: {arr.shape}")
    return arr


def load_modernbert(model_path: str, device: str, batch_size: int) -> ModernBERTReranker:
    if not _TORCH_AVAILABLE:
        raise SystemExit("PyTorch is required for ModernBERT inference.")
    # Try sentence-transformers CrossEncoder first.
    try:
        from sentence_transformers import CrossEncoder
        log.info("Trying sentence_transformers.CrossEncoder ...")
        model = CrossEncoder(model_path, device=device)

        def predict_ce(pairs: List[List[str]]) -> np.ndarray:
            raw = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            return _to_1d_scores(raw)

        log.info("ModernBERT loaded via sentence_transformers.CrossEncoder")
        return ModernBERTReranker("cross_encoder", predict_ce,
                                  "CrossEncoder.predict()")
    except Exception as e:  # noqa: BLE001
        log.warning("CrossEncoder load failed (%s) — falling back to HuggingFace.", e)

    # HF fallback.
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()
    n_labels = int(getattr(model.config, "num_labels", 1))
    id2label = dict(getattr(model.config, "id2label", {}) or {})
    rel_idx: Optional[int] = None
    rule = "logits[:, 0]  (num_labels == 1)"
    if n_labels > 1:
        for idx, label in id2label.items():
            if str(label).strip().lower() in {"exact", "relevant", "positive", "label_1", "1"}:
                rel_idx = int(idx)
                break
        rule = (f"logits[:, {rel_idx}]  (id2label={id2label})" if rel_idx is not None
                else f"max(logits) — no recognizable relevance label (id2label={id2label})")
    max_len = min(int(getattr(tokenizer, "model_max_length", 8192) or 8192), 8192)

    @torch.no_grad()
    def predict_hf(pairs: List[List[str]]) -> np.ndarray:
        scores: List[float] = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            inputs = tokenizer([p[0] for p in chunk], [p[1] for p in chunk],
                               padding=True, truncation=True, max_length=max_len,
                               return_tensors="pt").to(device)
            logits = model(**inputs).logits
            if logits.shape[-1] == 1:
                s = logits.squeeze(-1)
            elif rel_idx is not None:
                s = logits[:, rel_idx]
            else:
                s, _ = logits.max(dim=-1)
            scores.extend(s.detach().float().cpu().tolist())
        return np.asarray(scores, dtype=np.float64)

    log.info("ModernBERT loaded via HuggingFace fallback. Rule: %s", rule)
    return ModernBERTReranker("huggingface", predict_hf, rule)


# Build one candidate-list per query from the label rows.

@dataclass
class QueryGroup:
    query_id: str
    query_text: str
    products: List[Tuple[str, str]] = field(default_factory=list)


def build_query_groups(products: pd.DataFrame, queries: pd.DataFrame, labels: pd.DataFrame,
                       resolve_dups: bool, allow_unknown: bool
                       ) -> Tuple[List[QueryGroup], Dict[str, Any]]:
    diag = {"duplicate_query_product_rows": 0, "conflicting_duplicate_pairs_resolved": 0,
            "unknown_labels_remapped": 0, "label_distribution": {}, "skipped_queries_no_text": 0}

    unknown = ~labels["label"].isin(VALID_LABELS)
    if unknown.any():
        if not allow_unknown:
            head = labels.loc[unknown, "label"].value_counts().head(10).to_dict()
            raise SystemExit(
                f"Unknown labels: {head}. Allowed: {sorted(VALID_LABELS)}. "
                f"Use --allow-unknown-labels to remap to Irrelevant.")
        diag["unknown_labels_remapped"] = int(unknown.sum())
        log.warning("Remapping %d unknown labels to Irrelevant.", diag["unknown_labels_remapped"])
        labels = labels.copy()
        labels.loc[unknown, "label"] = "Irrelevant"

    # Resolve (query_id, product_id) duplicates by keeping the highest-priority label.
    pair_dups = labels.groupby(["query_id", "product_id"]).size()
    dup_keys = pair_dups[pair_dups > 1]
    if len(dup_keys):
        merged = labels.merge(dup_keys.reset_index()[["query_id", "product_id"]],
                              on=["query_id", "product_id"], how="inner")
        n_conflicts = int((merged.groupby(["query_id", "product_id"])["label"].nunique() > 1).sum())
        if n_conflicts and not resolve_dups:
            sample = merged.sort_values(["query_id", "product_id"]).head(20)
            raise SystemExit(
                f"{n_conflicts} (query, product) pairs have conflicting labels. "
                f"Use --resolve-duplicate-labels to keep the strongest.\n"
                f"Sample:\n{sample.to_string(index=False)}")
        if n_conflicts:
            log.warning("Resolved %d conflicting duplicate label pairs.", n_conflicts)
            diag["conflicting_duplicate_pairs_resolved"] = n_conflicts
        labels = (labels.assign(_p=labels["label"].map(LABEL_PRIORITY).fillna(-1).astype(int))
                        .sort_values(["query_id", "product_id", "_p"], ascending=[True, True, False])
                        .drop_duplicates(["query_id", "product_id"], keep="first")
                        .drop(columns="_p"))
        diag["duplicate_query_product_rows"] = int(dup_keys.sum() - len(dup_keys))

    diag["label_distribution"] = labels["label"].value_counts().to_dict()
    q_by_id = dict(zip(queries["query_id"].astype(str), queries["query"].astype(str)))
    groups: List[QueryGroup] = []
    for qid, sub in labels.groupby("query_id", sort=False):
        qid_s = str(qid)
        if qid_s not in q_by_id:
            diag["skipped_queries_no_text"] += 1
            continue
        prods = list(zip(sub["product_id"].astype(str), sub["label"].astype(str)))
        groups.append(QueryGroup(qid_s, q_by_id[qid_s], prods))
    return groups, diag


def is_evaluable(group: QueryGroup) -> bool:
    """Keep queries that have at least 2 candidates and at least one positive label
    under either gain mapping. The same filter is used for BM25, ModernBERT and
    random so they all score on the same query set."""
    if len(group.products) < 2:
        return False
    return any(WANDS_GRADED_GAINS.get(l, 0.0) > 0 or ESCI_STRICT_GAINS.get(l, 0.0) > 0
               for _, l in group.products)


# Build the per-product text strings and fit BM25 (no labels touched).

def build_product_text(products: pd.DataFrame, fields: Sequence[str]
                       ) -> Tuple[Dict[str, str], Dict[str, int]]:
    """For each pid: concatenate the requested fields. Returns (pid -> text, missing-counts)."""
    available = [f for f in fields if f in products.columns]
    missing = [f for f in fields if f not in products.columns]
    if missing:
        log.warning("Fields not in product.csv: %s (using %s)", missing, available)
    diag = {f: 0 for f in fields}
    idx: Dict[str, str] = {}
    for r in products.itertuples(index=False):
        pid = str(getattr(r, "product_id"))
        parts: List[str] = []
        for f in fields:
            val = str(getattr(r, f, "")) if f in products.columns else ""
            if not val.strip():
                diag[f] += 1
            else:
                parts.append(val)
        idx[pid] = " ".join(parts)
    return idx, diag


def fit_bm25(text_idx: Dict[str, str], preproc: Callable[[str], List[str]],
             k1: float, b: float, epsilon: float) -> BM25:
    return BM25(k1, b, epsilon).fit({pid: preproc(t) for pid, t in text_idx.items()})


def score_bm25(bm25: BM25, q_tokens: Sequence[str], pids: Sequence[str]) -> np.ndarray:
    return np.asarray([bm25.score(q_tokens, p) for p in pids], dtype=np.float64)


def per_query_minmax(scores: np.ndarray) -> np.ndarray:
    lo, hi = float(scores.min()), float(scores.max())
    return np.zeros_like(scores) if hi - lo <= 0.0 else (scores - lo) / (hi - lo)


def stable_seed(base: int, run_i: int, query_id: str) -> int:
    """A seed that is the same across Python processes. Python's built-in hash()
    is randomised by default, which makes random runs non-reproducible."""
    raw = f"{base}:{run_i}:{query_id}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little") & 0xFFFFFFFF


# Metrics for one query.

GRADED_VARIANTS = {"WANDS_graded": WANDS_GRADED_GAINS, "ESCI_strict": ESCI_STRICT_GAINS}
BINARY_VARIANTS = {"binary": BINARY_GAINS, "exact_only_binary": EXACT_ONLY_BINARY}
K_LIST = (10, 20)


def compute_metrics(cand_ids: Sequence[str], cand_labels: Sequence[str],
                    scores: Sequence[float]) -> Tuple[Dict[str, float], List[Tuple[str, float]]]:
    """Return all metrics for one query, plus the ranked (pid, score) list.

    nDCG comes from sklearn (tie-aware). MRR / MAP / Recall come from a real
    sorted ranking with (-score, product_id) as the tie-break.
    """
    out: Dict[str, float] = {}
    y_score = np.asarray([list(scores)], dtype=np.float64)
    for name, gains in GRADED_VARIANTS.items():
        y_true = np.asarray([[float(gains.get(l, 0.0)) for l in cand_labels]], dtype=np.float64)
        for k in K_LIST:
            out[f"{name}_nDCG@{k}"] = float(sklearn_ndcg_score(y_true, y_score, k=k))
        out[f"{name}_nDCG@All"] = float(sklearn_ndcg_score(y_true, y_score))
    ranked = sorted(zip(cand_ids, map(float, scores), cand_labels), key=lambda x: (-x[1], x[0]))
    ranked_pairs = [(r[0], r[1]) for r in ranked]
    rlabels = [r[2] for r in ranked]
    for name, gains in BINARY_VARIANTS.items():
        rb = [int(gains.get(l, 0)) for l in rlabels]
        ab = [int(gains.get(l, 0)) for l in cand_labels]
        out[f"{name}_MRR@10"] = mrr_at_k(rb, 10)
        out[f"{name}_MAP@10"] = map_at_k(rb, ab, 10)
        out[f"{name}_Recall@10"] = recall_at_k(rb, ab, 10)
        out[f"{name}_Recall@20"] = recall_at_k(rb, ab, 20)
        out[f"{name}_Recall@All"] = recall_at_k(rb, ab, None)
    return out, ranked_pairs


# Command-line arguments.

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--wands-dir", required=True)
    p.add_argument("--modernbert-path", required=True)
    p.add_argument("--out-dir", default="./runs/wands_fixed_eval")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-random-runs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--epsilon", type=float, default=0.25)
    p.add_argument("--hybrid-alpha", type=float, default=None,
                   help="If set, evaluate hybrid (NOT tuned on WANDS).")
    p.add_argument("--include-name-description-bm25", action="store_true")
    p.add_argument("--include-all-fields-ablation", action="store_true")
    p.add_argument("--resolve-duplicate-labels", action="store_true")
    p.add_argument("--allow-unknown-labels", action="store_true")
    return p.parse_args()


# Main entry point.

def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Fall back to CPU if CUDA was asked for but isn't available.
    if _TORCH_AVAILABLE and args.device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA was requested but is not available - running on CPU instead.")
        args.device = "cpu"

    log.info("WANDS fixed-model reranking | device=%s batch_size=%d seed=%d n_random=%d",
             args.device, args.batch_size, args.seed, args.n_random_runs)

    # 1. Load WANDS.
    products_df, queries_df, labels_df = load_wands(args.wands_dir)
    log.info("Loaded WANDS: %d products, %d queries, %d label rows",
             len(products_df), len(queries_df), len(labels_df))

    # 2. Build groups and keep only the ones we can score.
    all_groups, group_diag = build_query_groups(
        products_df, queries_df, labels_df,
        resolve_dups=args.resolve_duplicate_labels, allow_unknown=args.allow_unknown_labels,
    )
    n_total = len(all_groups)
    eval_groups = [g for g in all_groups if is_evaluable(g)]
    n_evaluated = len(eval_groups)
    skipped_lt2 = sum(1 for g in all_groups if len(g.products) < 2)
    skipped_no_positive = n_total - n_evaluated - skipped_lt2
    n_cands = [len(g.products) for g in eval_groups] or [0]
    log.info("Groups: %d total, %d evaluable (skip <2: %d, skip no-positive: %d). "
             "Candidates/query mean=%.1f median=%d range=[%d,%d]",
             n_total, n_evaluated, skipped_lt2, skipped_no_positive,
             float(np.mean(n_cands)), int(np.median(n_cands)), min(n_cands), max(n_cands))
    log.info("Label distribution: %s", group_diag["label_distribution"])

    # 3. Build the product text strings for each variant we plan to score.
    pidx_nf, nf_missing = build_product_text(products_df, MAIN_FIELDS_NAME_FEATURES)
    log.info("name+features missing-text counts: %s", nf_missing)
    pidx_nd: Optional[Dict[str, str]] = None
    pidx_af: Optional[Dict[str, str]] = None
    if args.include_name_description_bm25:
        pidx_nd, nd_missing = build_product_text(products_df, NAME_DESCRIPTION_FIELDS)
        log.info("name+description missing-text counts: %s", nd_missing)
    if args.include_all_fields_ablation:
        pidx_af, af_missing = build_product_text(products_df, ALL_TEXT_FIELDS)
        log.info("all-fields missing-text counts: %s", af_missing)

    # If a labeled product is missing from product.csv, add an empty entry for it
    # so BM25 still has something to score.
    label_pids = {pid for g in eval_groups for pid, _ in g.products}
    for idx in (pidx_nf, pidx_nd, pidx_af):
        if idx is None:
            continue
        for pid in label_pids:
            idx.setdefault(pid, "")

    # 4. Fit each BM25 variant on the product corpus (labels are not used).
    log.info("Fitting BM25 IDFs ...")
    bm25_best_nf = fit_bm25(pidx_nf, preproc_best, args.k1, args.b, args.epsilon)
    bm25_nop_nf = fit_bm25(pidx_nf, preproc_no_processing, args.k1, args.b, args.epsilon)
    bm25_nop_nd = (fit_bm25(pidx_nd, preproc_no_processing, args.k1, args.b, args.epsilon)
                   if pidx_nd is not None else None)
    bm25_best_af = (fit_bm25(pidx_af, preproc_best, args.k1, args.b, args.epsilon)
                    if pidx_af is not None else None)
    bm25_nop_af = (fit_bm25(pidx_af, preproc_no_processing, args.k1, args.b, args.epsilon)
                   if pidx_af is not None else None)
    idf_sizes = {
        "bm25_best_name_features": bm25_best_nf.n_docs,
        "bm25_no_processing_name_features": bm25_nop_nf.n_docs,
        "bm25_no_processing_name_description": bm25_nop_nd.n_docs if bm25_nop_nd else None,
        "bm25_best_all_text_fields": bm25_best_af.n_docs if bm25_best_af else None,
        "bm25_no_processing_all_text_fields": bm25_nop_af.n_docs if bm25_nop_af else None,
    }
    log.info("BM25 IDF corpus sizes: %s", idf_sizes)

    # 5. One-time product lookup dict so writing run_scores.csv stays fast.
    keep = [c for c in ["product_id", "product_name", "product_features", "product_description"]
            if c in products_df.columns]
    product_lookup: Dict[str, Dict[str, str]] = (
        products_df[keep].drop_duplicates("product_id").set_index("product_id").to_dict("index")
    )

    # 6. Load the trained ModernBERT.
    reranker = load_modernbert(args.modernbert_path, args.device, args.batch_size)

    # 7. Score every system on the same set of queries.
    main_systems: List[str] = ["bm25_best_name_features",
                               "bm25_no_processing_name_features",
                               "modernbert_name_features"]
    if pidx_nd is not None:
        main_systems.append("bm25_no_processing_name_description")
    if args.hybrid_alpha is not None:
        main_systems.append("hybrid_modernbert_bm25_best")
    if pidx_af is not None:
        main_systems += ["bm25_best_all_text_fields",
                         "bm25_no_processing_all_text_fields",
                         "modernbert_all_text_fields"]

    per_system_query_metrics: Dict[str, List[Dict[str, float]]] = {s: [] for s in main_systems}
    per_query_rows: List[Dict[str, Any]] = []
    run_scores_rows: List[Dict[str, Any]] = []

    log.info("Scoring %d evaluable queries across %d systems ...",
             n_evaluated, len(main_systems))
    for gi, g in enumerate(eval_groups):
        if gi % 500 == 0:
            log.info("  query %d/%d", gi + 1, n_evaluated)
        cand_ids = [pid for pid, _ in g.products]
        cand_labels = [lbl for _, lbl in g.products]

        q_tokens_best = preproc_best(g.query_text)
        q_tokens_nop = preproc_no_processing(g.query_text)
        q_text_best = " ".join(q_tokens_best)

        # Score each system. All score vectors stay in the original candidate order.
        scores: Dict[str, np.ndarray] = {
            "bm25_best_name_features": score_bm25(bm25_best_nf, q_tokens_best, cand_ids),
            "bm25_no_processing_name_features": score_bm25(bm25_nop_nf, q_tokens_nop, cand_ids),
        }
        # ModernBERT on product_name + product_features.
        prod_texts_best_nf = [" ".join(preproc_best(pidx_nf.get(p, ""))) for p in cand_ids]
        scores["modernbert_name_features"] = reranker.predict(
            [[q_text_best, t] for t in prod_texts_best_nf])

        if bm25_nop_nd is not None:
            scores["bm25_no_processing_name_description"] = score_bm25(
                bm25_nop_nd, q_tokens_nop, cand_ids)
        if args.hybrid_alpha is not None:
            scores["hybrid_modernbert_bm25_best"] = (
                args.hybrid_alpha * per_query_minmax(scores["modernbert_name_features"])
                + (1.0 - args.hybrid_alpha) * per_query_minmax(scores["bm25_best_name_features"]))
        if pidx_af is not None:
            scores["bm25_best_all_text_fields"] = score_bm25(bm25_best_af, q_tokens_best, cand_ids)
            scores["bm25_no_processing_all_text_fields"] = score_bm25(bm25_nop_af, q_tokens_nop, cand_ids)
            prod_texts_best_af = [" ".join(preproc_best(pidx_af.get(p, ""))) for p in cand_ids]
            scores["modernbert_all_text_fields"] = reranker.predict(
                [[q_text_best, t] for t in prod_texts_best_af])

        # Compute metrics and remember the rank of each product for run_scores.csv.
        system_rank: Dict[str, Dict[str, int]] = {}
        for sys_name, sc in scores.items():
            metrics, ranked = compute_metrics(cand_ids, cand_labels, sc.tolist())
            metrics["query_id"] = g.query_id
            metrics["n_candidates"] = len(cand_ids)
            per_system_query_metrics[sys_name].append(metrics)
            per_query_rows.append({"query_id": g.query_id, "model": sys_name,
                                   "n_candidates": len(cand_ids),
                                   **{k: v for k, v in metrics.items()
                                      if k not in {"query_id", "n_candidates"}}})
            system_rank[sys_name] = {pid: r + 1 for r, (pid, _) in enumerate(ranked)}

        # Build one row per (query, product) for run_scores.csv.
        prod_text_best_nf_by_pid = dict(zip(cand_ids, prod_texts_best_nf))
        for i, (pid, lbl) in enumerate(g.products):
            plk = product_lookup.get(pid, {})
            row: Dict[str, Any] = {
                "query_id": g.query_id, "product_id": pid, "label": lbl,
                "query_text_original": g.query_text,
                "product_name": str(plk.get("product_name", "")),
                "product_features": str(plk.get("product_features", "")),
                "product_description": str(plk.get("product_description", "")),
                "product_text_name_features_original": pidx_nf.get(pid, ""),
                "query_text_processed_best": q_text_best,
                "product_text_processed_name_features_best": prod_text_best_nf_by_pid[pid],
                "product_text_name_features_no_processing":
                    " ".join(preproc_no_processing(pidx_nf.get(pid, ""))),
                "modernbert_score": float(scores["modernbert_name_features"][i]),
                "bm25_best_name_features_score": float(scores["bm25_best_name_features"][i]),
                "bm25_no_processing_name_features_score":
                    float(scores["bm25_no_processing_name_features"][i]),
                "modernbert_rank": system_rank["modernbert_name_features"][pid],
                "bm25_best_name_features_rank": system_rank["bm25_best_name_features"][pid],
                "bm25_no_processing_name_features_rank":
                    system_rank["bm25_no_processing_name_features"][pid],
            }
            if bm25_nop_nd is not None:
                row["product_text_name_description_original"] = pidx_nd.get(pid, "")
                row["product_text_name_description_no_processing"] = " ".join(
                    preproc_no_processing(pidx_nd.get(pid, "")))
                row["bm25_no_processing_name_description_score"] = float(
                    scores["bm25_no_processing_name_description"][i])
                row["bm25_no_processing_name_description_rank"] = system_rank[
                    "bm25_no_processing_name_description"][pid]
            if "hybrid_modernbert_bm25_best" in scores:
                row["hybrid_score"] = float(scores["hybrid_modernbert_bm25_best"][i])
                row["hybrid_rank"] = system_rank["hybrid_modernbert_bm25_best"][pid]
            run_scores_rows.append(row)

    # 8. Random baseline. Uses the same queries as the real models so the
    # comparison is fair. Seeds are stable across Python processes.
    log.info("Random baseline: %d runs on %d evaluable queries ...",
             args.n_random_runs, n_evaluated)
    random_per_run: List[Dict[str, float]] = []
    random_per_query_runs: Dict[Any, List[Dict[str, float]]] = {}
    for run_i in range(args.n_random_runs):
        per_q: List[Dict[str, float]] = []
        for g in eval_groups:
            rng = np.random.default_rng(stable_seed(args.seed, run_i, g.query_id))
            cand_ids = [pid for pid, _ in g.products]
            cand_labels = [lbl for _, lbl in g.products]
            sc = rng.random(len(cand_ids))
            m, _ = compute_metrics(cand_ids, cand_labels, sc.tolist())
            per_q.append(m)
            random_per_query_runs.setdefault(g.query_id, []).append(m)
        agg = {k: float(np.mean([m[k] for m in per_q])) for k in per_q[0]}
        agg["run"] = run_i
        random_per_run.append(agg)

    # Per-query random mean across runs. One row per evaluated query, written
    # to per_query_metrics.csv so wands_significance.py can run paired tests.
    for g in eval_groups:
        runs = random_per_query_runs.get(g.query_id, [])
        if not runs:
            continue
        means = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        per_query_rows.append({"query_id": g.query_id, "model": "random_mean",
                               "n_candidates": len(g.products), **means})

    # 9. Average the per-query metrics into one number per system.
    summary: Dict[str, Dict[str, float]] = {}
    for sys_name, rows in per_system_query_metrics.items():
        if rows:
            keys = [k for k in rows[0] if k not in {"query_id", "n_candidates"}]
            summary[sys_name] = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    if random_per_run:
        keys = [k for k in random_per_run[0] if k != "run"]
        summary["random_mean"] = {k: float(np.mean([r[k] for r in random_per_run])) for k in keys}
        summary["random_std"] = {
            k: float(np.std([r[k] for r in random_per_run], ddof=1)) if len(random_per_run) > 1 else 0.0
            for k in keys
        }

    # 10. Save all output files.
    def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        fields_seen: List[str] = []
        for r in rows:
            for k in r:
                if k not in fields_seen:
                    fields_seen.append(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields_seen)
            w.writeheader()
            w.writerows(rows)
        log.info("Saved %s", path)

    out = args.out_dir
    skipped = {"lt2_candidates": skipped_lt2, "no_positive_label_either_variant": skipped_no_positive}
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"n_queries_total": n_total, "n_queries_evaluated": n_evaluated,
                   "skipped": skipped, "diagnostics": group_diag, "summary": summary},
                  f, indent=2)
    if summary:
        all_keys = sorted({k for v in summary.values() for k in v})
        write_csv(os.path.join(out, "metrics_summary.csv"),
                  [{"model": m, **{k: v.get(k, "") for k in all_keys}} for m, v in summary.items()])
    write_csv(os.path.join(out, "random_runs_metrics.csv"), random_per_run)
    write_csv(os.path.join(out, "per_query_metrics.csv"), per_query_rows)
    write_csv(os.path.join(out, "run_scores.csv"), run_scores_rows)

    cfg = {
        "wands_dir": args.wands_dir, "modernbert_path": args.modernbert_path,
        "device": args.device, "batch_size": args.batch_size, "seed": args.seed,
        "n_random_runs": args.n_random_runs,
        "bm25_params": {"k1": args.k1, "b": args.b, "epsilon": args.epsilon},
        "main_fields_name_features": list(MAIN_FIELDS_NAME_FEATURES),
        "name_description_fields": list(NAME_DESCRIPTION_FIELDS) if pidx_nd else None,
        "all_text_fields_ablation": list(ALL_TEXT_FIELDS) if pidx_af else None,
        "preprocessing": {
            "best": "clean_text > lower > hyphen_punct > units > ascii_fold | TOK | stem",
            "no_processing": "clean_text + tokenize only (case-sensitive)",
        },
        "gain_mappings": {"WANDS_graded": WANDS_GRADED_GAINS, "ESCI_strict": ESCI_STRICT_GAINS,
                          "binary": BINARY_GAINS, "exact_only_binary": EXACT_ONLY_BINARY},
        "hybrid_alpha": args.hybrid_alpha,
        "idf_corpus_sizes": idf_sizes,
        "modernbert_backend": reranker.backend, "modernbert_score_rule": reranker.rule,
        "ndcg_computation": "sklearn.metrics.ndcg_score (tie-aware averaging)",
        "mrr_map_recall_computation": "real ranked list with (-score, product_id ascending) tie-break",
        "shared_eval_groups": ("Every system, including random, is scored on the same set of "
                               "queries: at least 2 candidates and at least one positive "
                               "label under either gain mapping."),
        "random_seeding": "blake2b(seed, run_i, query_id) so the random runs are the same across processes.",
        "n_queries_total": n_total, "n_queries_evaluated": n_evaluated, "skipped": skipped,
        "diagnostics": group_diag,
        "thesis_caveats": [
            "We only rerank the products that WANDS has labels for. No retrieval.",
            "WANDS has no direct equivalent of ESCI's product_brand or product_color.",
            "The main product text is product_name + product_features.",
            "WANDS nDCG numbers are not directly comparable to ESCI nDCG numbers - "
            "the label taxonomies are different.",
            "BM25 IDF is fit on the product text only, no labels.",
            "No WANDS labels are used for model choice, tuning or calibration.",
        ],
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # 11. Print a short summary table.
    fmt = lambda v: f"{float(v):.4f}" if v not in ("", None) else "  -   "
    print(f"\n{'=' * 110}\n WANDS fixed-model reranking — summary "
          f"(total={n_total}, evaluated={n_evaluated}, skipped={dict(skipped)})\n{'=' * 110}")
    print(f"{'model':<40} {'variant':<22} {'nDCG@10':>9} {'nDCG@20':>9} "
          f"{'nDCG@All':>9} {'MRR@10':>8} {'MAP@10':>8} {'R@10':>7} {'R@20':>7} {'R@All':>7}")
    print("-" * 110)
    for sys_name in main_systems:
        s = summary.get(sys_name, {})
        if not s:
            continue
        for v in ("WANDS_graded", "ESCI_strict"):
            print(f"{sys_name:<40} {v:<22} {fmt(s.get(v + '_nDCG@10')):>9} "
                  f"{fmt(s.get(v + '_nDCG@20')):>9} {fmt(s.get(v + '_nDCG@All')):>9} "
                  f"{fmt(s.get('binary_MRR@10')):>8} {fmt(s.get('binary_MAP@10')):>8} "
                  f"{fmt(s.get('binary_Recall@10')):>7} {fmt(s.get('binary_Recall@20')):>7} "
                  f"{fmt(s.get('binary_Recall@All')):>7}")
    if "random_mean" in summary:
        rm, rs = summary["random_mean"], summary["random_std"]
        for v in ("WANDS_graded", "ESCI_strict"):
            print(f"{'random':<40} {v:<22} "
                  f"{rm.get(v + '_nDCG@10', 0):.4f}±{rs.get(v + '_nDCG@10', 0):.4f} "
                  f"{rm.get(v + '_nDCG@20', 0):.4f}±{rs.get(v + '_nDCG@20', 0):.4f} "
                  f"{rm.get(v + '_nDCG@All', 0):.4f}±{rs.get(v + '_nDCG@All', 0):.4f}   "
                  f"{rm.get('binary_MRR@10', 0):.4f}   {rm.get('binary_MAP@10', 0):.4f}  "
                  f"{rm.get('binary_Recall@10', 0):.4f}  {rm.get('binary_Recall@20', 0):.4f}  "
                  f"{rm.get('binary_Recall@All', 0):.4f}")
    print(f"{'=' * 110}\nOutputs: {os.path.abspath(out)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Interrupted.")
        sys.exit(130)
