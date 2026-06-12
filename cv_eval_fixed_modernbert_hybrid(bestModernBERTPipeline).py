"""5-fold CV for BM25 vs ModernBERT vs Hybrid on ESCI.

Default run:
  1. ModernBERT is retrained from answerdotai/ModernBERT-base on each fold's
     training side using the ModernBERT-selected pipeline (title + brand +
     color + bullet_points; clean_text, normalize_units, ASCII fold). Inner
     validation drives early stopping only.
  2. BM25 uses the BM25-selected pipeline (title + brand + color; attrs,
     lowercase, ASCII fold, hyphen/punct, units, tokenize, stem) and fits IDF
     on the held-out fold's products.
  3. Hybrid uses fixed alpha = 0.96, picked earlier on the ESCI validation
     split by select_hybrid_bm25_modernbert.py.
  4. BM25, ModernBERT and Hybrid are scored on the held-out fold.

With --select-alpha-per-fold the script picks alpha inside each fold on the
inner-validation split instead. This is a sensitivity check, not the main run.

Folds are made over train + test queries only. Validation queries are added to
every fold's training side and never appear in inner-val or outer eval. This
matches cv_compare_bm25_modernbert(bestBM25Pipeline).py so the folds line up.

Hybrid score:
    hybrid = alpha * ModernBERT_norm + (1 - alpha) * BM25_norm
each component is min-max normalized per query (constant vector -> zeros).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderModelCardData
from sentence_transformers.cross_encoder.losses import LambdaLoss
from sentence_transformers.cross_encoder.trainer import CrossEncoderTrainer
from sentence_transformers.cross_encoder.training_args import CrossEncoderTrainingArguments
from sentence_transformers.evaluation import SentenceEvaluator
from sklearn.metrics import ndcg_score as sklearn_ndcg_score
from sklearn.model_selection import KFold
from tqdm import tqdm
from transformers import EarlyStoppingCallback

from text_preproc import (
    BASIC_TOKEN_RE,
    GRADED_GAINS,
    MULTI_DASH_RE,
    PUNCT_RE,
    STEMMER,
    ascii_fold,
    clean_text,
    normalize_attrs,
    normalize_units,
)


METRICS = ("graded_nDCG@10", "graded_nDCG@20", "graded_nDCG@All")

BM25_CONFIG = {
    "config_id": "F21_C0108",
    "fields": ("title", "brand", "color"),
    "pipeline": "attrs > lowercase > ascii_fold > hyphen_punct > units | TOK | stem",
}

MODERNBERT_CONFIG = {
    "pipeline_id": "P2_light_norm_high_signal",
    "fields": ("title", "brand", "color", "bullet_points"),
    "preprocessing": "clean_text > normalize_units > ascii_fold",
}

PARQUET_COLUMNS = [
    "query_id", "product_id", "query", "esci_label",
    "product_title", "product_brand", "product_color", "product_bullet_point",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="5-fold CV: retrain ModernBERT per fold and compare BM25, ModernBERT and Hybrid.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", default="./data/esci_english_splits")
    p.add_argument("--out-dir", default="./runs/true_cv_bm25_modernbert_hybrid")
    p.add_argument("--base-model", default="answerdotai/ModernBERT-base")
    p.add_argument("--k-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-queries", type=int, default=0)
    p.add_argument("--max-seq-len", type=int, default=8192,
                   help="ModernBERT-base native max.")
    p.add_argument("--num-epochs", type=float, default=1)
    p.add_argument("--train-batch-size", type=int, default=2)
    p.add_argument("--mini-batch-size", type=int, default=4,
                   help="Matches the best-ModernBERT-pipeline training; dropped from 8 to avoid OOM with bullet_points.")
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--prediction-batch-size", type=int, default=64)
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--epsilon", type=float, default=0.25)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--inner-val-fraction", type=float, default=0.1)
    p.add_argument("--eval-steps", type=int, default=250)
    p.add_argument("--early-stopping-patience", type=int, default=5)
    p.add_argument("--hybrid-alpha", type=float, default=0.96,
                   help="Fixed hybrid alpha used in every fold. Default 0.96 is what "
                        "select_hybrid_bm25_modernbert.py picked on the ESCI validation split. "
                        "Ignored if --select-alpha-per-fold is set.")
    p.add_argument("--select-alpha-per-fold", action="store_true",
                   help="Re-pick alpha inside each fold on the inner-validation split (sensitivity check).")
    p.add_argument("--alpha-grid-step", type=float, default=0.01,
                   help="Alpha grid step, only used with --select-alpha-per-fold.")
    return p.parse_args()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# BM25 preprocessing (best BM25 pipeline)

def bm25_preproc(text: str) -> List[str]:
    text = normalize_attrs(clean_text(text))
    text = text.lower()
    text = ascii_fold(text)
    text = PUNCT_RE.sub(" ", MULTI_DASH_RE.sub(" ", text))
    text = normalize_units(text)
    return [STEMMER.stem(t) for t in BASIC_TOKEN_RE.findall(text)]


def bm25_product_tokens(fields: Dict[str, str]) -> List[str]:
    tokens: List[str] = []
    for f in BM25_CONFIG["fields"]:
        tokens.extend(bm25_preproc(fields.get(f, "")))
    return tokens


# ModernBERT preprocessing (best ModernBERT pipeline)

def modernbert_preproc(text: str) -> str:
    text = clean_text(text)
    text = normalize_units(text)
    text = ascii_fold(text)
    return " ".join(text.split())


def modernbert_product_text(fields: Dict[str, str]) -> str:
    parts = [modernbert_preproc(fields.get(f, "")) for f in MODERNBERT_CONFIG["fields"]]
    return " ".join(p for p in parts if p)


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
            for token in tokens:
                counts[token] += 1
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

    def score(self, query_tokens: Sequence[str], pid: str) -> float:
        tf = self.tf.get(pid)
        if not tf:
            return 0.0
        dl = self.dl[pid]
        score = 0.0
        for token in query_tokens:
            freq = tf.get(token, 0)
            if freq == 0:
                continue
            idf = self.idf.get(token, 0.0)
            if idf < 0:
                idf = self.epsilon * self.avg_idf
            denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * freq * (self.k1 + 1) / denom
        return score


# data loading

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
                products[pid] = {
                    "title": clean_text(row.product_title),
                    "brand": clean_text(row.product_brand),
                    "color": clean_text(row.product_color),
                    "bullet_points": clean_text(row.product_bullet_point),
                }
            qid = f"{split_name}_{int(row.query_id)}"
            if qid not in queries:
                queries[qid] = {"query": clean_text(row.query), "candidates": []}
            queries[qid]["candidates"].append({"product_id": pid, "label": str(row.esci_label)})
    n_candidates = sum(len(q["candidates"]) for q in queries.values())
    print(f"  combined: {len(queries)} queries, {len(products)} products, {n_candidates} rows")
    return products, queries


def subsample_queries(
    products: Dict[str, Dict[str, str]],
    queries: Dict[str, Dict[str, Any]],
    max_queries: int,
    seed: int,
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, Any]], List[str]]:
    all_qids = sorted(queries)
    if max_queries <= 0 or len(all_qids) <= max_queries:
        return products, queries, all_qids
    rng = np.random.RandomState(seed)
    selected = sorted(rng.choice(all_qids, size=max_queries, replace=False).tolist())
    queries = {qid: queries[qid] for qid in selected}
    needed_pids = {cand["product_id"] for q in queries.values() for cand in q["candidates"]}
    products = {pid: products[pid] for pid in needed_pids if pid in products}
    print(f"  subsampled before folding: {len(selected)} queries, {len(products)} products")
    return products, queries, selected


# listwise dataset and inner-val evaluator for ModernBERT training

def build_listwise_dataset(
    qids: Sequence[str],
    queries: Dict[str, Dict[str, Any]],
    query_text_by_qid: Dict[str, str],
    product_text_by_pid: Dict[str, str],
) -> Dataset:
    rows_query: List[str] = []
    rows_documents: List[List[str]] = []
    rows_labels: List[List[float]] = []
    for qid in qids:
        candidates = queries[qid]["candidates"]
        if len(candidates) < 2:
            continue
        gains = [float(GRADED_GAINS.get(c["label"], 0)) for c in candidates]
        if sum(gains) == 0:
            continue
        rows_query.append(query_text_by_qid[qid])
        rows_documents.append([product_text_by_pid.get(c["product_id"], "") for c in candidates])
        rows_labels.append(gains)
    return Dataset.from_dict({"query": rows_query, "documents": rows_documents, "labels": rows_labels})


class GradedESCIRerankingEvaluator(SentenceEvaluator):
    def __init__(
        self,
        qids: Sequence[str],
        queries: Dict[str, Dict[str, Any]],
        query_text_by_qid: Dict[str, str],
        product_text_by_pid: Dict[str, str],
        name: str,
        batch_size: int,
    ):
        super().__init__()
        self.name = name
        self.batch_size = batch_size
        self.primary_metric = f"{name}_graded_ndcg@All"
        self.samples = []
        for qid in qids:
            candidates = queries[qid]["candidates"]
            docs = [product_text_by_pid.get(c["product_id"], "") for c in candidates]
            gains = [float(GRADED_GAINS.get(c["label"], 0)) for c in candidates]
            if len(docs) >= 2 and sum(gains) > 0:
                self.samples.append((query_text_by_qid[qid], docs, gains))

    def __call__(self, model, output_path=None, epoch=-1, steps=-1):
        ndcg10, ndcg20, ndcgall = [], [], []
        for query, docs, gains in self.samples:
            scores = model.predict([[query, doc] for doc in docs], batch_size=self.batch_size, show_progress_bar=False)
            y_true = np.asarray([gains], dtype=np.float64)
            y_score = np.asarray([np.asarray(scores, dtype=np.float64)])
            ndcg10.append(float(sklearn_ndcg_score(y_true, y_score, k=10)))
            ndcg20.append(float(sklearn_ndcg_score(y_true, y_score, k=20)))
            ndcgall.append(float(sklearn_ndcg_score(y_true, y_score)))
        return {
            f"{self.name}_graded_ndcg@10": float(np.mean(ndcg10)),
            f"{self.name}_graded_ndcg@20": float(np.mean(ndcg20)),
            f"{self.name}_graded_ndcg@All": float(np.mean(ndcgall)),
        }


def split_inner_train_val(qids: Sequence[str], val_fraction: float, seed: int) -> Tuple[List[str], List[str]]:
    shuffled = list(qids)
    rng = np.random.RandomState(seed)
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_fraction))
    n_val = min(max(1, n_val), len(shuffled) - 1)
    return shuffled[n_val:], shuffled[:n_val]


# per-fold ModernBERT training

def train_modernbert_for_fold(
    fold_idx: int,
    inner_train_qids: Sequence[str],
    inner_val_qids: Sequence[str],
    queries: Dict[str, Dict[str, Any]],
    mb_query_text: Dict[str, str],
    mb_product_text: Dict[str, str],
    args: argparse.Namespace,
) -> Tuple[CrossEncoder, str]:
    fold_dir = os.path.join(args.out_dir, f"fold_{fold_idx}")
    model_dir = os.path.join(fold_dir, "model")
    trainer_dir = os.path.join(fold_dir, "trainer")
    os.makedirs(fold_dir, exist_ok=True)

    set_all_seeds(args.seed + fold_idx)
    train_dataset = build_listwise_dataset(inner_train_qids, queries, mb_query_text, mb_product_text)
    if len(train_dataset) == 0:
        raise ValueError(f"Fold {fold_idx} has no trainable query groups after filtering.")
    evaluator = GradedESCIRerankingEvaluator(
        inner_val_qids, queries, mb_query_text, mb_product_text,
        name="esci-val", batch_size=args.prediction_batch_size,
    )
    if not evaluator.samples:
        raise ValueError(f"Fold {fold_idx} has no evaluable inner-validation query groups.")

    print(
        f"  fold {fold_idx}: training ModernBERT from {args.base_model} on "
        f"{len(train_dataset)} inner-train query groups; early stopping on "
        f"{len(evaluator.samples)} inner-val query groups"
    )
    model = CrossEncoder(
        args.base_model,
        num_labels=1,
        max_length=args.max_seq_len,
        model_card_data=CrossEncoderModelCardData(
            language="en",
            license="apache-2.0",
            model_name="ModernBERT-base trained on Amazon ESCI fold (P2_light_norm_high_signal)",
        ),
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=CrossEncoderTrainingArguments(
            output_dir=trainer_dir,
            num_train_epochs=args.num_epochs,
            per_device_train_batch_size=args.train_batch_size,
            per_device_eval_batch_size=args.train_batch_size,
            learning_rate=args.learning_rate,
            warmup_ratio=0.1,
            fp16=args.fp16,
            bf16=args.bf16,
            dataloader_num_workers=4,
            load_best_model_at_end=True,
            metric_for_best_model="esci-val_graded_ndcg@All",
            eval_strategy="steps",
            eval_steps=args.eval_steps,
            save_strategy="steps",
            save_steps=args.eval_steps,
            save_total_limit=2,
            logging_steps=100,
            logging_first_step=True,
            run_name=f"true-cv-hybrid-fold-{fold_idx}",
            seed=args.seed + fold_idx,
            data_seed=args.seed + fold_idx,
        ),
        train_dataset=train_dataset,
        loss=LambdaLoss(model=model, mini_batch_size=args.mini_batch_size),
        evaluator=evaluator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    )
    trainer.train()
    model.save_pretrained(model_dir)
    return model, model_dir


# per-query scoring (BM25 + ModernBERT)

def score_queries(
    qids: Sequence[str],
    queries: Dict[str, Dict[str, Any]],
    bm25: BM25,
    bm25_query_tokens: Dict[str, List[str]],
    mb_query_text: Dict[str, str],
    mb_product_text: Dict[str, str],
    model: CrossEncoder,
    prediction_batch_size: int,
    desc: str,
) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """For every evaluable query (>= 2 candidates, sum(gains) > 0), return
    (qid, gains, bm25_raw, modernbert_raw) as equal-length numpy arrays.
    Call bm25.fit_idf on the right product pool before calling this.
    ModernBERT predictions are batched across queries."""
    evaluable: List[str] = []
    pairs: List[List[str]] = []
    offsets: List[int] = [0]
    per_query_gains: List[np.ndarray] = []
    per_query_bm25: List[np.ndarray] = []

    for qid in qids:
        cands = queries[qid]["candidates"]
        gains = np.asarray([float(GRADED_GAINS.get(c["label"], 0)) for c in cands], dtype=np.float64)
        if len(cands) < 2 or gains.sum() == 0:
            continue
        bm25_scores = np.asarray(
            [bm25.score(bm25_query_tokens[qid], c["product_id"]) for c in cands],
            dtype=np.float64,
        )
        for c in cands:
            pairs.append([mb_query_text[qid], mb_product_text.get(c["product_id"], "")])
        evaluable.append(qid)
        offsets.append(offsets[-1] + len(cands))
        per_query_gains.append(gains)
        per_query_bm25.append(bm25_scores)

    if not pairs:
        return []

    print(f"  {desc}: scoring {len(pairs)} pairs with ModernBERT ...")
    mb_all = np.asarray(
        model.predict(pairs, batch_size=prediction_batch_size, show_progress_bar=False),
        dtype=np.float64,
    )
    if mb_all.ndim == 2 and mb_all.shape[1] == 1:
        mb_all = mb_all[:, 0]

    out: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for i, qid in enumerate(evaluable):
        s, e = offsets[i], offsets[i + 1]
        out.append((qid, per_query_gains[i], per_query_bm25[i], mb_all[s:e]))
    return out


# hybrid helpers and alpha selection

def per_query_minmax(scores: np.ndarray) -> np.ndarray:
    mn, mx = float(scores.min()), float(scores.max())
    if mx == mn:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)


def ndcg_at_ks(gains: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray([gains], dtype=np.float64)
    y_score = np.asarray([scores], dtype=np.float64)
    return {
        "graded_nDCG@10": float(sklearn_ndcg_score(y_true, y_score, k=10)),
        "graded_nDCG@20": float(sklearn_ndcg_score(y_true, y_score, k=20)),
        "graded_nDCG@All": float(sklearn_ndcg_score(y_true, y_score)),
    }


def mean_metrics(per_query_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    if not per_query_metrics:
        return {m: float("nan") for m in METRICS}
    return {m: float(np.mean([q[m] for q in per_query_metrics])) for m in METRICS}


def select_alpha(
    inner_val_scored: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    alphas: np.ndarray,
) -> Tuple[float, Dict[float, Dict[str, float]], Dict[str, float], Dict[str, float]]:
    """Return (selected_alpha, per_alpha_metrics, bm25_metrics, mb_metrics).
    Tie-break: highest nDCG@All, then highest nDCG@10, then smaller alpha."""
    normalized: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    bm25_q: List[Dict[str, float]] = []
    mb_q: List[Dict[str, float]] = []
    for _qid, gains, bm25_raw, mb_raw in inner_val_scored:
        normalized.append((gains, per_query_minmax(bm25_raw), per_query_minmax(mb_raw)))
        bm25_q.append(ndcg_at_ks(gains, bm25_raw))
        mb_q.append(ndcg_at_ks(gains, mb_raw))

    bm25_metrics = mean_metrics(bm25_q)
    mb_metrics = mean_metrics(mb_q)

    per_alpha: Dict[float, Dict[str, float]] = {}
    for alpha in alphas:
        alpha_f = float(alpha)
        per_q: List[Dict[str, float]] = []
        for gains, bm25_norm, mb_norm in normalized:
            hybrid = alpha_f * mb_norm + (1.0 - alpha_f) * bm25_norm
            per_q.append(ndcg_at_ks(gains, hybrid))
        per_alpha[alpha_f] = mean_metrics(per_q)

    best_alpha, _ = max(
        per_alpha.items(),
        key=lambda kv: (kv[1]["graded_nDCG@All"], kv[1]["graded_nDCG@10"], -kv[0]),
    )
    return best_alpha, per_alpha, bm25_metrics, mb_metrics


def evaluate_eval_fold(
    eval_scored: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    alpha: float,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], int]:
    bm25_q: List[Dict[str, float]] = []
    mb_q: List[Dict[str, float]] = []
    hybrid_q: List[Dict[str, float]] = []
    for _qid, gains, bm25_raw, mb_raw in eval_scored:
        bm25_q.append(ndcg_at_ks(gains, bm25_raw))
        mb_q.append(ndcg_at_ks(gains, mb_raw))
        hybrid = alpha * per_query_minmax(mb_raw) + (1.0 - alpha) * per_query_minmax(bm25_raw)
        hybrid_q.append(ndcg_at_ks(gains, hybrid))
    return mean_metrics(bm25_q), mean_metrics(mb_q), mean_metrics(hybrid_q), len(eval_scored)


# CSV writer

def write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path}")


# main

def main() -> None:
    args = parse_args()
    if args.fp16:
        args.bf16 = False
    if not 0 < args.inner_val_fraction < 1:
        raise ValueError("--inner-val-fraction must be between 0 and 1.")
    set_all_seeds(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    alpha_mode_label = (
        f"per-fold alpha selection (sensitivity analysis, step={args.alpha_grid_step})"
        if args.select_alpha_per_fold
        else f"fixed alpha={args.hybrid_alpha:.4f} (validation-selected)"
    )
    print("=" * 88)
    print(f"True k-fold CV: BM25 vs ModernBERT vs Hybrid  |  {alpha_mode_label}")
    print(f"Base model: {args.base_model}")
    print(f"BM25:       {BM25_CONFIG['config_id']} | {'+'.join(BM25_CONFIG['fields'])} | {BM25_CONFIG['pipeline']}")
    print(f"ModernBERT: {MODERNBERT_CONFIG['pipeline_id']} | {'+'.join(MODERNBERT_CONFIG['fields'])} | "
          f"{MODERNBERT_CONFIG['preprocessing']}")
    print(f"k={args.k_folds} | seed={args.seed} | max_queries={args.max_queries or 'all'} | "
          f"inner_val_fraction={args.inner_val_fraction}")
    print("=" * 88)

    print("\n[1/5] Loading data")
    products, queries = load_combined(args.data_dir)
    products, queries, all_qids = subsample_queries(products, queries, args.max_queries, args.seed)

    print("\n[2/5] Preprocessing products and queries (BM25 tokens + ModernBERT P2 text)")
    bm25_tokens_by_pid: Dict[str, List[str]] = {}
    mb_text_by_pid: Dict[str, str] = {}
    for pid, fields in tqdm(products.items(), desc="  products"):
        bm25_tokens_by_pid[pid] = bm25_product_tokens(fields)
        mb_text_by_pid[pid] = modernbert_product_text(fields)

    bm25_query_tokens: Dict[str, List[str]] = {}
    mb_query_text: Dict[str, str] = {}
    for qid in tqdm(all_qids, desc="  queries"):
        q_text = queries[qid]["query"]
        bm25_query_tokens[qid] = bm25_preproc(q_text)
        mb_query_text[qid] = modernbert_preproc(q_text)

    bm25 = BM25(k1=args.k1, b=args.b, epsilon=args.epsilon)
    bm25.index_documents(bm25_tokens_by_pid)

    cv_qids = [qid for qid in all_qids if not qid.startswith("validation_")]
    val_qids = [qid for qid in all_qids if qid.startswith("validation_")]
    print(f"\n[3/5] Running {args.k_folds} folds over {len(cv_qids)} train+test queries "
          f"(+{len(val_qids)} validation queries added to every training side)")

    alphas = np.round(np.arange(0.0, 1.0 + 1e-9, args.alpha_grid_step), 6)

    fold_metric_rows: List[Dict[str, Any]] = []
    fold_difference_rows: List[Dict[str, Any]] = []
    alpha_by_fold_rows: List[Dict[str, Any]] = []
    fold_selected_alphas: List[float] = []
    fold_model_dirs: List[str] = []

    kfold = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
    for fold_idx, (train_idx, eval_idx) in enumerate(kfold.split(cv_qids), start=1):
        eval_qids = [cv_qids[i] for i in eval_idx]
        outer_train_qids = [cv_qids[i] for i in train_idx]
        inner_train_qids, inner_val_qids = split_inner_train_val(
            outer_train_qids, args.inner_val_fraction, args.seed + fold_idx,
        )
        inner_train_qids = inner_train_qids + val_qids

        print("\n" + "-" * 88)
        print(f"Fold {fold_idx}/{args.k_folds}: {len(inner_train_qids)} inner-train, "
              f"{len(inner_val_qids)} inner-val, {len(eval_qids)} outer held-out queries")

        model, model_dir = train_modernbert_for_fold(
            fold_idx, inner_train_qids, inner_val_qids,
            queries, mb_query_text, mb_text_by_pid, args,
        )
        fold_model_dirs.append(model_dir)

        # alpha for this fold: fixed by default, re-picked per fold for sensitivity
        if args.select_alpha_per_fold:
            inner_val_pids = {c["product_id"] for qid in inner_val_qids for c in queries[qid]["candidates"]}
            bm25.fit_idf(inner_val_pids)
            inner_scored = score_queries(
                inner_val_qids, queries, bm25, bm25_query_tokens,
                mb_query_text, mb_text_by_pid, model, args.prediction_batch_size,
                desc=f"fold {fold_idx} inner-val",
            )
            selected_alpha, per_alpha, inner_bm25, inner_mb = select_alpha(inner_scored, alphas)
            print(f"  selected alpha = {selected_alpha:.4f} (inner-val graded nDCG@All, sensitivity analysis)")
            for a in alphas:
                a_f = float(a)
                alpha_by_fold_rows.append({
                    "fold": fold_idx,
                    "alpha": a_f,
                    "inner_val_hybrid_graded_nDCG@10": per_alpha[a_f]["graded_nDCG@10"],
                    "inner_val_hybrid_graded_nDCG@20": per_alpha[a_f]["graded_nDCG@20"],
                    "inner_val_hybrid_graded_nDCG@All": per_alpha[a_f]["graded_nDCG@All"],
                    "inner_val_bm25_graded_nDCG@10": inner_bm25["graded_nDCG@10"],
                    "inner_val_bm25_graded_nDCG@20": inner_bm25["graded_nDCG@20"],
                    "inner_val_bm25_graded_nDCG@All": inner_bm25["graded_nDCG@All"],
                    "inner_val_modernbert_graded_nDCG@10": inner_mb["graded_nDCG@10"],
                    "inner_val_modernbert_graded_nDCG@20": inner_mb["graded_nDCG@20"],
                    "inner_val_modernbert_graded_nDCG@All": inner_mb["graded_nDCG@All"],
                    "selected_alpha_for_fold": (a_f == selected_alpha),
                })
        else:
            selected_alpha = float(args.hybrid_alpha)
            print(f"  using fixed alpha = {selected_alpha:.4f} (validation-selected; no inner-val search)")

        fold_selected_alphas.append(selected_alpha)

        # score the held-out fold
        eval_pids = {c["product_id"] for qid in eval_qids for c in queries[qid]["candidates"]}
        bm25.fit_idf(eval_pids)
        eval_scored = score_queries(
            eval_qids, queries, bm25, bm25_query_tokens,
            mb_query_text, mb_text_by_pid, model, args.prediction_batch_size,
            desc=f"fold {fold_idx} outer eval",
        )
        bm25_eval, mb_eval, hybrid_eval, n_eval = evaluate_eval_fold(eval_scored, selected_alpha)

        for system_name, system_metrics in (("bm25", bm25_eval), ("modernbert", mb_eval), ("hybrid", hybrid_eval)):
            row = {
                "fold": fold_idx,
                "system": system_name,
                "n_queries_evaluated": n_eval,
                "selected_alpha": selected_alpha if system_name == "hybrid" else "",
            }
            row.update(system_metrics)
            fold_metric_rows.append(row)

        diff_row = {"fold": fold_idx, "n_queries_evaluated": n_eval, "selected_alpha": selected_alpha}
        for m in METRICS:
            diff_row[f"modernbert_minus_bm25_{m}"] = mb_eval[m] - bm25_eval[m]
            diff_row[f"hybrid_minus_bm25_{m}"] = hybrid_eval[m] - bm25_eval[m]
            diff_row[f"hybrid_minus_modernbert_{m}"] = hybrid_eval[m] - mb_eval[m]
        fold_difference_rows.append(diff_row)

        print(f"  graded_nDCG@All  BM25={bm25_eval['graded_nDCG@All']:.4f}  "
              f"ModernBERT={mb_eval['graded_nDCG@All']:.4f}  Hybrid={hybrid_eval['graded_nDCG@All']:.4f}  "
              f"(alpha={selected_alpha:.4f})")

        del model, eval_scored
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # summary across folds
    print("\n[4/5] Summarizing across folds")
    systems = ("bm25", "modernbert", "hybrid")
    summary_rows: List[Dict[str, Any]] = []
    summary_json_metrics: Dict[str, Any] = {}
    for system_name in systems:
        per_fold = [r for r in fold_metric_rows if r["system"] == system_name]
        row: Dict[str, Any] = {"system": system_name, "n_folds": len(per_fold)}
        for m in METRICS:
            vals = np.asarray([r[m] for r in per_fold], dtype=np.float64)
            row[f"{m}_mean"] = float(vals.mean())
            row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row)
        summary_json_metrics[system_name] = {k: v for k, v in row.items() if k != "system"}

    alpha_arr = np.asarray(fold_selected_alphas, dtype=np.float64)
    alpha_summary = {
        "mean": float(alpha_arr.mean()),
        "std": float(alpha_arr.std(ddof=1)) if len(alpha_arr) > 1 else 0.0,
        "per_fold": [float(a) for a in alpha_arr],
    }

    # write outputs
    print("\n[5/5] Saving outputs")
    fold_metrics_path = os.path.join(args.out_dir, "fold_metrics.csv")
    fold_differences_path = os.path.join(args.out_dir, "fold_differences.csv")
    alpha_by_fold_path = os.path.join(args.out_dir, "alpha_by_fold.csv")
    summary_csv_path = os.path.join(args.out_dir, "cv_summary.csv")
    summary_json_path = os.path.join(args.out_dir, "cv_summary.json")

    write_csv(
        fold_metrics_path,
        ["fold", "system", "n_queries_evaluated", "selected_alpha"] + list(METRICS),
        fold_metric_rows,
    )
    diff_fields = ["fold", "n_queries_evaluated", "selected_alpha"] + [
        f"{prefix}_{m}"
        for prefix in ("modernbert_minus_bm25", "hybrid_minus_bm25", "hybrid_minus_modernbert")
        for m in METRICS
    ]
    write_csv(fold_differences_path, diff_fields, fold_difference_rows)

    if args.select_alpha_per_fold:
        alpha_fields = [
            "fold", "alpha",
            "inner_val_hybrid_graded_nDCG@10", "inner_val_hybrid_graded_nDCG@20", "inner_val_hybrid_graded_nDCG@All",
            "inner_val_bm25_graded_nDCG@10", "inner_val_bm25_graded_nDCG@20", "inner_val_bm25_graded_nDCG@All",
            "inner_val_modernbert_graded_nDCG@10", "inner_val_modernbert_graded_nDCG@20", "inner_val_modernbert_graded_nDCG@All",
            "selected_alpha_for_fold",
        ]
        write_csv(alpha_by_fold_path, alpha_fields, alpha_by_fold_rows)

    summary_fields = ["system", "n_folds"] + [f"{m}_mean" for m in METRICS] + [f"{m}_std" for m in METRICS]
    write_csv(summary_csv_path, summary_fields, summary_rows)

    alpha_summary_path = os.path.join(args.out_dir, "selected_alpha_summary.csv")
    alpha_summary_rows: List[Dict[str, Any]] = [
        {"fold": str(i + 1), "selected_alpha": float(a)}
        for i, a in enumerate(alpha_arr)
    ]
    alpha_summary_rows.append({"fold": "mean", "selected_alpha": alpha_summary["mean"]})
    alpha_summary_rows.append({"fold": "std", "selected_alpha": alpha_summary["std"]})
    write_csv(alpha_summary_path, ["fold", "selected_alpha"], alpha_summary_rows)

    analysis_type = (
        "true k-fold CV with per-fold ModernBERT retraining and per-fold hybrid alpha selection (sensitivity analysis)"
        if args.select_alpha_per_fold
        else "true k-fold CV with per-fold ModernBERT retraining and fixed validation-selected hybrid alpha"
    )
    outer_holdout_statement = (
        "ModernBERT and the Hybrid were evaluated in true k-fold cross-validation. In each fold, "
        "ModernBERT was retrained from the pretrained base on the fold's training side using the "
        "ModernBERT-selected pipeline. The hybrid interpolation weight was re-selected inside the fold "
        "on the inner validation split (graded nDCG@All, tie-broken by nDCG@10 then smaller alpha) as a "
        "sensitivity analysis, and the outer held-out fold was used only for final fold evaluation."
        if args.select_alpha_per_fold
        else "ModernBERT and the Hybrid were evaluated in true k-fold cross-validation. In each fold, "
        "ModernBERT was retrained from the pretrained base on the fold's training side using the "
        "ModernBERT-selected pipeline. The hybrid uses the fixed interpolation weight alpha selected "
        "earlier on the original ESCI validation split, and the outer held-out fold was used only for "
        "final fold evaluation."
    )
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "analysis_type": analysis_type,
                "k_folds": args.k_folds,
                "seed": args.seed,
                "fold_construction": (
                    "KFold(n_splits=k_folds, shuffle=True, random_state=seed) over train+test queries "
                    "(qid scheme {split_name}_{query_id}). Validation queries are excluded from every "
                    "outer eval fold and are added to every fold's inner-training set as extra training "
                    "data. The outer training side is further split into inner-train and inner-val "
                    "(inner_val_fraction). The outer held-out fold is never used for ModernBERT training, "
                    "early stopping, alpha selection, or any other model selection."
                ),
                "outer_holdout_statement": outer_holdout_statement,
                "hybrid_alpha": float(args.hybrid_alpha),
                "hybrid_alpha_source": (
                    "selected once on the original ESCI validation split by "
                    "select_hybrid_bm25_modernbert.py and treated as a fixed model-choice parameter, "
                    "like the selected BM25 and ModernBERT input pipelines."
                ),
                "alpha_selection_inside_folds": bool(args.select_alpha_per_fold),
                "selected_alpha_per_fold": alpha_summary,
                "bm25_config": {
                    "config_id": BM25_CONFIG["config_id"],
                    "fields": list(BM25_CONFIG["fields"]),
                    "preprocessing": BM25_CONFIG["pipeline"],
                    "k1": args.k1, "b": args.b, "epsilon": args.epsilon,
                    "idf_fitting": (
                        "For each fold, BM25 IDF is fit on the outer held-out fold's candidate products "
                        "(and additionally on the inner-val products when --select-alpha-per-fold is used). "
                        "No relevance labels are used; IDF uses only product text. Robertson IDF with "
                        "epsilon-floored strictly negative IDF."
                    ),
                },
                "modernbert_config": {
                    "pipeline_id": MODERNBERT_CONFIG["pipeline_id"],
                    "fields": list(MODERNBERT_CONFIG["fields"]),
                    "preprocessing": MODERNBERT_CONFIG["preprocessing"],
                    "base_model": args.base_model,
                    "retrained_per_fold": True,
                },
                "hybrid_formula": (
                    "hybrid = alpha * ModernBERT_norm + (1 - alpha) * BM25_norm, where each component is "
                    "per-query min-max normalized (constant vector -> zeros)."
                ),
                "alpha_grid": {
                    "step": args.alpha_grid_step,
                    "n_values": len(alphas),
                    "selection_criterion": "max inner-val graded nDCG@All, tie-break by nDCG@10, then smaller alpha",
                    "used_only_with_select_alpha_per_fold": True,
                },
                "gain_mapping": (
                    "official ESCI / KDD Cup 2022 Task 1 graded gains "
                    "(Exact=1.0, Substitute=0.1, Complement=0.01, Irrelevant=0.0). These gains are used "
                    "for nDCG and as ModernBERT training labels."
                ),
                "training_hyperparameters": {
                    "num_epochs": args.num_epochs,
                    "train_batch_size": args.train_batch_size,
                    "mini_batch_size": args.mini_batch_size,
                    "learning_rate": args.learning_rate,
                    "warmup_ratio": 0.1,
                    "max_seq_len": args.max_seq_len,
                    "prediction_batch_size": args.prediction_batch_size,
                    "bf16": args.bf16,
                    "fp16": args.fp16,
                },
                "early_stopping_settings": {
                    "eval_strategy": "steps",
                    "eval_steps": args.eval_steps,
                    "save_strategy": "steps",
                    "save_steps": args.eval_steps,
                    "load_best_model_at_end": True,
                    "metric_for_best_model": "esci-val_graded_ndcg@All",
                    "early_stopping_patience": args.early_stopping_patience,
                },
                "evaluation_filtering": (
                    "Query groups with fewer than 2 candidates or with sum(graded_gains) == 0 are skipped "
                    "consistently for BM25, ModernBERT, and Hybrid."
                ),
                "number_of_cv_queries_train_test": len(cv_qids),
                "number_of_validation_queries_added_to_training": len(val_qids),
                "fold_model_dirs": fold_model_dirs,
                "metrics": summary_json_metrics,
            },
            f,
            indent=2,
            allow_nan=False,
        )
    print(f"  wrote {summary_json_path}")

    print("\n" + "=" * 88)
    print(" Per-fold CV results (graded nDCG@All)")
    print("=" * 88)
    print(f"{'fold':>4}  {'alpha':>6}  {'BM25':>10}  {'ModernBERT':>12}  {'Hybrid':>10}  "
          f"{'MB - BM25':>10}  {'H - MB':>10}")
    for row in fold_difference_rows:
        f_idx = row["fold"]
        bm25_val = next(r["graded_nDCG@All"] for r in fold_metric_rows if r["fold"] == f_idx and r["system"] == "bm25")
        mb_val = next(r["graded_nDCG@All"] for r in fold_metric_rows if r["fold"] == f_idx and r["system"] == "modernbert")
        hy_val = next(r["graded_nDCG@All"] for r in fold_metric_rows if r["fold"] == f_idx and r["system"] == "hybrid")
        print(f"{f_idx:>4}  {row['selected_alpha']:>6.3f}  {bm25_val:>10.4f}  {mb_val:>12.4f}  "
              f"{hy_val:>10.4f}  {row['modernbert_minus_bm25_graded_nDCG@All']:>+10.4f}  "
              f"{row['hybrid_minus_modernbert_graded_nDCG@All']:>+10.4f}")
    print("-" * 88)
    print(f"selected_alpha mean = {alpha_summary['mean']:.4f}  std = {alpha_summary['std']:.4f}  "
          f"per_fold = {alpha_summary['per_fold']}")
    print("=" * 88)
    print(f"\nWrote outputs to {args.out_dir}/")


if __name__ == "__main__":
    main()
