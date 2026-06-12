"""Hybrid BM25 + ModernBERT reranker on Amazon ESCI.

Picks the linear-interpolation weight alpha on the validation split (graded
nDCG@All), then reports BM25, ModernBERT, and the selected hybrid on the
held-out test split. Saves alpha_search.csv, test_metrics.json,
test_per_query.csv, test_per_candidate.csv, and hybrid_config.json so a later
WANDS or CV script can reconstruct the same hybrid setup. No retraining.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ndcg_score as sklearn_ndcg_score

from sentence_transformers import CrossEncoder

import text_preproc as bp

logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
log = logging.getLogger("hybrid")


# BM25 component (best BM25 pipeline)

BM25_FIELDS = ("title", "brand", "color")
BM25_COLS = {"title": "product_title", "brand": "product_brand", "color": "product_color"}


def bm25_preproc(text: str) -> List[str]:
    """normalize attrs, lowercase, ASCII fold, strip hyphens/punctuation,
    normalize units, tokenize, then stem."""
    text = bp.normalize_attrs(bp.clean_text(text))
    text = text.lower()
    text = bp.ascii_fold(text)
    text = bp.PUNCT_RE.sub(" ", bp.MULTI_DASH_RE.sub(" ", text))
    text = bp.normalize_units(text)
    return [bp.STEMMER.stem(t) for t in bp.BASIC_TOKEN_RE.findall(text)]


def bm25_product_tokens(product: Dict[str, str]) -> List[str]:
    tokens: List[str] = []
    for f in BM25_FIELDS:
        tokens.extend(bm25_preproc(product.get(BM25_COLS[f], "")))
    return tokens


class BM25:
    """Robertson BM25 with an epsilon floor on negative IDF. IDF is fit once
    on the split's product corpus; scoring is on the fly."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float, b: float, epsilon: float):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        n = len(corpus_tokens)
        self.avgdl = float(np.mean([len(d) for d in corpus_tokens])) if n else 0.0
        df: Counter = Counter()
        for tokens in corpus_tokens:
            for t in set(tokens):
                df[t] += 1
        raw_idf = {t: math.log((n - dft + 0.5) / (dft + 0.5)) for t, dft in df.items()}
        avg_idf = sum(raw_idf.values()) / max(len(raw_idf), 1)
        floor = epsilon * avg_idf
        # only floor strictly negative IDF; matches the other BM25 implementations here
        self.idf = {t: (floor if v < 0 else v) for t, v in raw_idf.items()}

    def score(self, q_tokens: Sequence[str], doc_tokens: Sequence[str]) -> float:
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        denom_norm = self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
        s = 0.0
        for q in q_tokens:
            v = self.idf.get(q)
            if v is None:
                continue
            f = tf.get(q, 0)
            if f == 0:
                continue
            s += v * (f * (self.k1 + 1)) / (f + denom_norm)
        return s


# ModernBERT component (best ModernBERT pipeline)
# Keep field set, field order, and modernbert_preproc steps in sync with
# train_modernbert_tomaarsen(best_modernbert_pipeline).py so the model sees the
# same text it was trained on.

MB_FIELDS = ("title", "brand", "color", "bullet_points")
MB_COLS = {
    "title": "product_title",
    "brand": "product_brand",
    "color": "product_color",
    "bullet_points": "product_bullet_point",
}


def modernbert_preproc(text: str) -> str:
    """clean text, normalize units, ASCII fold, collapse whitespace."""
    text = bp.clean_text(text)
    text = bp.normalize_units(text)
    text = bp.ascii_fold(text)
    return " ".join(text.split())


def modernbert_product_text(product: Dict[str, str]) -> str:
    parts = [modernbert_preproc(product.get(MB_COLS[f], "")) for f in MB_FIELDS]
    return " ".join(p for p in parts if p)


def to_1d_scores(raw) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D score vector, got shape {arr.shape}")
    return arr


# data loading

@dataclass
class ESCISplit:
    queries: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    products: Dict[str, Dict[str, str]] = field(default_factory=dict)


def load_split(path: str) -> ESCISplit:
    log.info("Loading %s", path)
    df = pd.read_parquet(path)
    split = ESCISplit()
    for row in df.itertuples(index=False):
        pid = str(row.product_id)
        if pid not in split.products:
            split.products[pid] = {
                "product_title": bp.clean_text(getattr(row, "product_title", "")),
                "product_brand": bp.clean_text(getattr(row, "product_brand", "")),
                "product_color": bp.clean_text(getattr(row, "product_color", "")),
                "product_bullet_point": bp.clean_text(getattr(row, "product_bullet_point", "")),
            }
        qid = int(row.query_id)
        if qid not in split.queries:
            split.queries[qid] = {"query": bp.clean_text(row.query), "candidates": []}
        split.queries[qid]["candidates"].append({"product_id": pid, "label": str(row.esci_label)})
    log.info("  %d queries, %d products", len(split.queries), len(split.products))
    return split


# scoring and metric helpers

def per_query_minmax(scores: np.ndarray) -> np.ndarray:
    mn, mx = float(scores.min()), float(scores.max())
    if mx == mn:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)


def ndcg_at_ks(gains: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray([gains], dtype=np.float64)
    y_score = np.asarray([scores], dtype=np.float64)
    return {
        "nDCG@10": float(sklearn_ndcg_score(y_true, y_score, k=10)),
        "nDCG@20": float(sklearn_ndcg_score(y_true, y_score, k=20)),
        "nDCG@All": float(sklearn_ndcg_score(y_true, y_score)),
    }


def score_split(split: ESCISplit, model: CrossEncoder, batch_size: int,
                k1: float, b: float, epsilon: float) -> Dict[int, Dict[str, Any]]:
    """Score every (query, candidate) pair on this split with BM25 and ModernBERT.
    Fits BM25 IDF on the split's products, then returns per-query raw score arrays:
    qid -> {candidates, bm25_raw, modernbert_raw, gains}."""
    log.info("  preprocessing %d products", len(split.products))
    bm25_tokens_by_pid: Dict[str, List[str]] = {}
    mb_text_by_pid: Dict[str, str] = {}
    for pid, prod in split.products.items():
        bm25_tokens_by_pid[pid] = bm25_product_tokens(prod)
        mb_text_by_pid[pid] = modernbert_product_text(prod)

    log.info("  fitting BM25 IDF on %d products", len(bm25_tokens_by_pid))
    bm25 = BM25(list(bm25_tokens_by_pid.values()), k1=k1, b=b, epsilon=epsilon)

    eval_qids: List[int] = []
    pairs: List[List[str]] = []
    offsets: List[int] = [0]
    cand_lists: List[List[Dict[str, str]]] = []
    bm25_scores_list: List[np.ndarray] = []
    gains_list: List[np.ndarray] = []

    for qid, qg in split.queries.items():
        cands = qg["candidates"]
        gains = np.asarray([float(bp.GRADED_GAINS.get(c["label"], 0)) for c in cands], dtype=np.float64)
        if len(cands) < 2 or gains.sum() == 0:
            continue
        q_bm25 = bm25_preproc(qg["query"])
        bm25_scores = np.asarray(
            [bm25.score(q_bm25, bm25_tokens_by_pid[c["product_id"]]) for c in cands],
            dtype=np.float64,
        )
        q_mb = modernbert_preproc(qg["query"])
        for c in cands:
            pairs.append([q_mb, mb_text_by_pid.get(c["product_id"], "")])
        eval_qids.append(qid)
        offsets.append(offsets[-1] + len(cands))
        cand_lists.append(cands)
        bm25_scores_list.append(bm25_scores)
        gains_list.append(gains)

    log.info("  scoring %d pairs with ModernBERT (batch_size=%d) ...", len(pairs), batch_size)
    mb_all = to_1d_scores(model.predict(pairs, batch_size=batch_size, show_progress_bar=False))

    per_query: Dict[int, Dict[str, Any]] = {}
    for i, qid in enumerate(eval_qids):
        s, e = offsets[i], offsets[i + 1]
        per_query[qid] = {
            "candidates": cand_lists[i],
            "bm25_raw": bm25_scores_list[i],
            "modernbert_raw": mb_all[s:e],
            "gains": gains_list[i],
        }
    return per_query


def hybrid_metrics(per_query: Dict[int, Dict[str, Any]], alphas: Sequence[float]
                   ) -> Tuple[Dict[str, Dict[str, float]], Dict[int, Dict[str, Dict[str, float]]]]:
    """Mean nDCG @10/@20/@All for BM25, ModernBERT and each alpha hybrid."""
    systems = ["bm25", "modernbert"] + [f"hybrid_a{a:.4f}" for a in alphas]
    sums = {s: {"nDCG@10": 0.0, "nDCG@20": 0.0, "nDCG@All": 0.0} for s in systems}
    per_query_metrics: Dict[int, Dict[str, Dict[str, float]]] = {}
    n = 0
    for qid, info in per_query.items():
        gains, bm25_raw, mb_raw = info["gains"], info["bm25_raw"], info["modernbert_raw"]
        bm25_norm = per_query_minmax(bm25_raw)
        mb_norm = per_query_minmax(mb_raw)
        m = {"bm25": ndcg_at_ks(gains, bm25_raw), "modernbert": ndcg_at_ks(gains, mb_raw)}
        for a in alphas:
            hybrid = a * mb_norm + (1.0 - a) * bm25_norm
            m[f"hybrid_a{a:.4f}"] = ndcg_at_ks(gains, hybrid)
        per_query_metrics[qid] = m
        for s in systems:
            for k in sums[s]:
                sums[s][k] += m[s][k]
        n += 1
    agg = {s: {k: (sums[s][k] / n if n > 0 else float("nan")) for k in sums[s]} for s in systems}
    return agg, per_query_metrics


def select_alpha(agg_val: Dict[str, Dict[str, float]], alphas: Sequence[float]) -> float:
    """Pick alpha with highest val nDCG@All. Tie-break: higher nDCG@10, then smaller alpha."""
    best: float = alphas[0]
    best_key: Tuple[float, float, float] = (-math.inf, -math.inf, math.inf)
    for a in alphas:
        m = agg_val[f"hybrid_a{a:.4f}"]
        key = (m["nDCG@All"], m["nDCG@10"], -a)
        if key > best_key:
            best_key, best = key, a
    return best


def parse_alpha_grid(s: str) -> List[float]:
    return [float(p) for p in s.split(",") if p.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./data/esci_english_splits")
    p.add_argument("--modernbert-path", required=True)
    p.add_argument("--out-dir", default="./runs/hybrid_bm25_modernbert")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-seq-len", type=int, default=8192,
                   help="Passed to CrossEncoder; ModernBERT-base native max.")
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--epsilon", type=float, default=0.25)
    # 101-value alpha grid in steps of 0.01. Sweeping alpha is essentially free
    # once the raw BM25 and ModernBERT scores are computed.
    p.add_argument("--alpha-grid",
                   default=",".join(f"{i / 100:.2f}" for i in range(0, 101)))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log.info("Wrote %s", path)


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    alphas = parse_alpha_grid(args.alpha_grid)

    if args.device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA requested but not available; falling back to CPU.")
        args.device = "cpu"

    log.info("Loading ModernBERT from %s on %s ...", args.modernbert_path, args.device)
    model = CrossEncoder(args.modernbert_path, device=args.device, max_length=args.max_seq_len)
    try:
        max_seq_len = int(model.max_length)
    except Exception:
        max_seq_len = None

    # validation: score, sweep alpha, pick the best
    val_split = load_split(os.path.join(args.data_dir, "validation.parquet"))
    log.info("Scoring validation split ...")
    val_per_query = score_split(val_split, model, args.batch_size, args.k1, args.b, args.epsilon)
    val_agg, _ = hybrid_metrics(val_per_query, alphas)
    selected_alpha = select_alpha(val_agg, alphas)
    log.info("Selected alpha = %.4f (validation nDCG@All)", selected_alpha)

    # alpha_search.csv
    bm25_val = val_agg["bm25"]; mb_val = val_agg["modernbert"]
    alpha_rows = []
    for a in alphas:
        h = val_agg[f"hybrid_a{a:.4f}"]
        alpha_rows.append({
            "alpha": a,
            "val_hybrid_nDCG@10": h["nDCG@10"], "val_hybrid_nDCG@20": h["nDCG@20"], "val_hybrid_nDCG@All": h["nDCG@All"],
            "val_bm25_nDCG@10": bm25_val["nDCG@10"], "val_bm25_nDCG@20": bm25_val["nDCG@20"], "val_bm25_nDCG@All": bm25_val["nDCG@All"],
            "val_modernbert_nDCG@10": mb_val["nDCG@10"], "val_modernbert_nDCG@20": mb_val["nDCG@20"], "val_modernbert_nDCG@All": mb_val["nDCG@All"],
        })
    write_csv(os.path.join(args.out_dir, "alpha_search.csv"), alpha_rows)

    # test: score, aggregate at the selected alpha
    test_split = load_split(os.path.join(args.data_dir, "test.parquet"))
    log.info("Scoring test split ...")
    test_per_query = score_split(test_split, model, args.batch_size, args.k1, args.b, args.epsilon)
    test_agg, test_pq_m = hybrid_metrics(test_per_query, [selected_alpha])
    bm25_test = test_agg["bm25"]; mb_test = test_agg["modernbert"]
    hyb_test = test_agg[f"hybrid_a{selected_alpha:.4f}"]

    # test_per_query.csv
    pq_rows = []
    for qid, info in test_per_query.items():
        m = test_pq_m[qid]
        hyb_key = f"hybrid_a{selected_alpha:.4f}"
        pq_rows.append({
            "query_id": qid, "n_candidates": len(info["candidates"]),
            "bm25_nDCG@10": m["bm25"]["nDCG@10"], "bm25_nDCG@20": m["bm25"]["nDCG@20"], "bm25_nDCG@All": m["bm25"]["nDCG@All"],
            "modernbert_nDCG@10": m["modernbert"]["nDCG@10"], "modernbert_nDCG@20": m["modernbert"]["nDCG@20"], "modernbert_nDCG@All": m["modernbert"]["nDCG@All"],
            "hybrid_nDCG@10": m[hyb_key]["nDCG@10"], "hybrid_nDCG@20": m[hyb_key]["nDCG@20"], "hybrid_nDCG@All": m[hyb_key]["nDCG@All"],
        })
    write_csv(os.path.join(args.out_dir, "test_per_query.csv"), pq_rows)

    # test_per_candidate.csv
    cand_rows = []
    for qid, info in test_per_query.items():
        cands = info["candidates"]
        bm25_raw = info["bm25_raw"]; mb_raw = info["modernbert_raw"]
        bm25_norm = per_query_minmax(bm25_raw); mb_norm = per_query_minmax(mb_raw)
        hybrid = selected_alpha * mb_norm + (1.0 - selected_alpha) * bm25_norm
        order = sorted(range(len(cands)), key=lambda i: (-hybrid[i], cands[i]["product_id"]))
        rank_by_idx = {i: r + 1 for r, i in enumerate(order)}
        for i, c in enumerate(cands):
            prod = test_split.products.get(c["product_id"], {})
            cand_rows.append({
                "query_id": qid, "product_id": c["product_id"], "esci_label": c["label"],
                "bm25_raw_score": float(bm25_raw[i]), "modernbert_raw_score": float(mb_raw[i]),
                "bm25_norm_score": float(bm25_norm[i]), "modernbert_norm_score": float(mb_norm[i]),
                "hybrid_score": float(hybrid[i]), "hybrid_rank": rank_by_idx[i],
                "product_title": prod.get("product_title", ""),
                "product_brand": prod.get("product_brand", ""),
                "product_color": prod.get("product_color", ""),
            })
    write_csv(os.path.join(args.out_dir, "test_per_candidate.csv"), cand_rows)

    # test_metrics.json
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "selected_alpha": selected_alpha,
            "selected_by": "validation graded nDCG@All",
            "test_used_for_selection": False,
            "n_queries_evaluated": {
                "validation": len(val_per_query),
                "test": len(test_per_query),
            },
            "validation": {
                "bm25": bm25_val, "modernbert": mb_val,
                "hybrid": val_agg[f"hybrid_a{selected_alpha:.4f}"],
            },
            "test": {"bm25": bm25_test, "modernbert": mb_test, "hybrid": hyb_test},
            "test_diff_hybrid_minus_bm25": {k: hyb_test[k] - bm25_test[k] for k in hyb_test},
            "test_diff_hybrid_minus_modernbert": {k: hyb_test[k] - mb_test[k] for k in hyb_test},
        }, f, indent=2)
    log.info("Wrote test_metrics.json")

    # hybrid_config.json so WANDS / CV scripts can reuse the same setup
    with open(os.path.join(args.out_dir, "hybrid_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "hybrid_type": "per_query_minmax_linear_score_fusion",
            "selected_alpha": selected_alpha,
            "alpha_weight_meaning": "alpha * ModernBERT + (1-alpha) * BM25",
            "normalization": "per-query min-max; all-tied score vector maps to zeros",
            "selected_by": "validation graded nDCG@All on ESCI validation split",
            "test_used_for_selection": False,
            "alpha_grid": alphas,
            "tie_break": "higher validation nDCG@10, then smaller alpha",
            "bm25_component": {
                "fields": list(BM25_FIELDS),
                "preprocessing": ("clean_text > normalize_attrs > lowercase > ascii_fold > "
                                  "hyphen_punct > normalize_units > tokenization > stemming"),
                "k1": args.k1, "b": args.b, "epsilon": args.epsilon,
                "idf_policy": "fit on target product text only; no labels",
            },
            "modernbert_component": {
                "model_path": args.modernbert_path,
                "fields": list(MB_FIELDS),
                "preprocessing": "clean_text > normalize_units > ascii_fold",
                "max_seq_len": max_seq_len,
                "score_source": "CrossEncoder.predict",
                "required_training_input_pipeline": (
                    "The loaded ModernBERT model must have been trained with the same "
                    "fields and preprocessing listed here. Loading a model trained on a "
                    "different input will give meaningless scores."),
            },
            "cross_dataset_note": (
                "On WANDS the fields listed here have to be mapped to the WANDS schema. "
                "WANDS has no brand or color field; the project's WANDS evaluator uses "
                "product_name + product_features instead."),
            "gain_mapping": {
                "Exact": 1.0, "Substitute": 0.1, "Complement": 0.01, "Irrelevant": 0.0,
            },
            "method_note": (
                "Each component uses its own selected input pipeline: BM25 uses the "
                "BM25-selected lexical preprocessing, ModernBERT uses the ModernBERT-"
                "selected neural input pipeline. The final score is a validation-"
                "selected linear blend of per-query min-max normalized scores. The "
                "point is to test the strongest hybrid built from each method's best "
                "pipeline, not to force both components to share one preprocessing."),
        }, f, indent=2)
    log.info("Wrote hybrid_config.json")

    # console summary
    print()
    print("=" * 72)
    print(f"Hybrid alpha = {selected_alpha:.4f}   (selected on validation graded nDCG@All)")
    print("=" * 72)
    print(f"  TEST  BM25       nDCG@10={bm25_test['nDCG@10']:.4f}  @20={bm25_test['nDCG@20']:.4f}  @All={bm25_test['nDCG@All']:.4f}")
    print(f"  TEST  ModernBERT nDCG@10={mb_test['nDCG@10']:.4f}  @20={mb_test['nDCG@20']:.4f}  @All={mb_test['nDCG@All']:.4f}")
    print(f"  TEST  Hybrid     nDCG@10={hyb_test['nDCG@10']:.4f}  @20={hyb_test['nDCG@20']:.4f}  @All={hyb_test['nDCG@All']:.4f}")
    print()
    print(f"  diff hybrid - bm25       @All = {hyb_test['nDCG@All'] - bm25_test['nDCG@All']:+.4f}")
    print(f"  diff hybrid - modernbert @All = {hyb_test['nDCG@All'] - mb_test['nDCG@All']:+.4f}")
    print(f"\nWrote outputs to {args.out_dir}/")
    print()
    print("Example command:")
    print("  python select_hybrid_bm25_modernbert.py \\")
    print("    --data-dir ./data/esci_english_splits \\")
    print("    --modernbert-path ./models/reranker-ModernBERT-base-esci-P2_light_norm_high_signal-lambda/final \\")
    print("    --out-dir ./runs/hybrid_bm25_modernbert \\")
    print("    --batch-size 32 --device cuda")


if __name__ == "__main__":
    main()
