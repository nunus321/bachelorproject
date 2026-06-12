"""5-fold CV for BM25 vs ModernBERT on ESCI.

Each fold retrains ModernBERT from answerdotai/ModernBERT-base on the training
side and scores it on the held-out fold. The training side is split again into
inner train/val; only the inner-val split drives early stopping. BM25 uses the
fixed selected fair-comparison pipeline and fits IDF on the products of the
outer held-out fold (the collection being ranked). IDF uses only product text;
no labels.

Folds are made over train + test queries only. Validation queries were used
earlier to pick the input pipeline, so they never appear in an outer eval fold;
they are added to every fold's training side as extra training data.

A random baseline is also scored on each held-out fold (each candidate list
shuffled and averaged). It gives the score floor and shows whether that floor
is stable across the random query splits.

Both methods use:
  fields: title + brand + color
  preprocessing: attrs > lowercase > ascii_fold > hyphen/punct > units > tokenize > stem

The point is to check whether the BM25 vs ModernBERT comparison is stable
across different query-level splits.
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
from scipy import stats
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
    BINARY_GAINS,
    GRADED_GAINS,
    MULTI_DASH_RE,
    PUNCT_RE,
    STEMMER,
    ascii_fold,
    clean_text,
    normalize_attrs,
    normalize_units,
)


METRICS = [
    "graded_nDCG@10",
    "graded_nDCG@20",
    "graded_nDCG@All",
    "binary_nDCG@10",
    "binary_nDCG@20",
    "binary_nDCG@All",
    "graded_MRR@10",
    "graded_Recall@10",
    "graded_MAP@10",
    "binary_MRR@10",
    "binary_Recall@10",
    "binary_MAP@10",
]

BM25_CONFIG = {
    "config_id": "F21_C0108",
    "fields": ("title", "brand", "color"),
    "pipeline": "attrs > lowercase > ascii_fold > hyphen_punct > units | TOK | stem",
}

PARQUET_COLUMNS = [
    "query_id",
    "product_id",
    "query",
    "esci_label",
    "product_title",
    "product_brand",
    "product_color",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="True k-fold CV: retrain ModernBERT per fold and compare with fixed BM25.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", default="./data/esci_english_splits")
    parser.add_argument("--out-dir", default="./runs/true_cv_modernbert_vs_bm25")
    parser.add_argument("--base-model", default="answerdotai/ModernBERT-base")
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--num-epochs", type=float, default=1)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--mini-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--prediction-batch-size", type=int, default=64)
    parser.add_argument("--random-runs", type=int, default=100,
                        help="Random shuffles per held-out query, averaged into the random baseline.")
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--epsilon", type=float, default=0.25)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--inner-val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    return parser.parse_args()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocessed_tokens(text: str) -> List[str]:
    """normalize attrs, lowercase, ASCII fold, strip hyphens/punctuation,
    normalize units, tokenize, then stem."""
    text = normalize_attrs(clean_text(text))
    text = text.lower()
    text = ascii_fold(text)
    text = PUNCT_RE.sub(" ", MULTI_DASH_RE.sub(" ", text))
    text = normalize_units(text)
    return [STEMMER.stem(t) for t in BASIC_TOKEN_RE.findall(text)]


def product_tokens(fields: Dict[str, str]) -> List[str]:
    tokens: List[str] = []
    for field in BM25_CONFIG["fields"]:
        tokens.extend(preprocessed_tokens(fields.get(field, "")))
    return tokens


def product_text(fields: Dict[str, str]) -> str:
    return " ".join(
        filter(None, (" ".join(preprocessed_tokens(fields.get(f, ""))) for f in BM25_CONFIG["fields"]))
    )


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


class BM25:
    def __init__(self, k1: float, b: float, epsilon: float):
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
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


def mrr_at_k(ranked_gains: Sequence[float], k: int) -> float:
    for idx, gain in enumerate(ranked_gains[:k]):
        if gain > 0:
            return 1.0 / (idx + 1)
    return 0.0


def recall_at_k(ranked_gains: Sequence[float], all_gains: Sequence[float], k: int) -> float:
    n_relevant = sum(g > 0 for g in all_gains)
    return sum(g > 0 for g in ranked_gains[:k]) / n_relevant if n_relevant else 0.0


def ap_at_k(ranked_gains: Sequence[float], all_gains: Sequence[float], k: int) -> float:
    n_relevant = sum(g > 0 for g in all_gains)
    if not n_relevant:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for idx, gain in enumerate(ranked_gains[:k]):
        if gain > 0:
            hits += 1
            precision_sum += hits / (idx + 1)
    return precision_sum / n_relevant


def evaluate_query(
    candidate_ids: Sequence[str],
    label_of: Dict[str, str],
    score_of: Dict[str, float],
) -> Optional[Dict[str, float]]:
    graded_all = [float(GRADED_GAINS.get(label_of.get(pid, ""), 0)) for pid in candidate_ids]
    if len(candidate_ids) < 2 or sum(graded_all) == 0:
        return None

    binary_all = [float(BINARY_GAINS.get(label_of.get(pid, ""), 0)) for pid in candidate_ids]
    ranked = sorted(candidate_ids, key=lambda pid: (-score_of.get(pid, 0.0), pid))
    graded_ranked = [float(GRADED_GAINS.get(label_of.get(pid, ""), 0)) for pid in ranked]
    binary_ranked = [float(BINARY_GAINS.get(label_of.get(pid, ""), 0)) for pid in ranked]

    y_true_g = np.asarray([graded_all], dtype=np.float64)
    y_true_b = np.asarray([binary_all], dtype=np.float64)
    y_score = np.asarray([[score_of.get(pid, 0.0) for pid in candidate_ids]], dtype=np.float64)

    out: Dict[str, float] = {}
    for k in (10, 20):
        out[f"graded_nDCG@{k}"] = float(sklearn_ndcg_score(y_true_g, y_score, k=k))
        out[f"binary_nDCG@{k}"] = float(sklearn_ndcg_score(y_true_b, y_score, k=k))
    out["graded_nDCG@All"] = float(sklearn_ndcg_score(y_true_g, y_score))
    out["binary_nDCG@All"] = float(sklearn_ndcg_score(y_true_b, y_score))
    out["graded_MRR@10"] = mrr_at_k(graded_ranked, 10)
    out["graded_Recall@10"] = recall_at_k(graded_ranked, graded_all, 10)
    out["graded_MAP@10"] = ap_at_k(graded_ranked, graded_all, 10)
    out["binary_MRR@10"] = mrr_at_k(binary_ranked, 10)
    out["binary_Recall@10"] = recall_at_k(binary_ranked, binary_all, 10)
    out["binary_MAP@10"] = ap_at_k(binary_ranked, binary_all, 10)
    return out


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
        if sum(gains) == 0:  # all-irrelevant group gives LambdaLoss no ranking signal
            continue
        rows_query.append(query_text_by_qid[qid])
        rows_documents.append([product_text_by_pid.get(c["product_id"], "") for c in candidates])
        rows_labels.append(gains)

    return Dataset.from_dict({"query": rows_query, "documents": rows_documents, "labels": rows_labels})


class GradedESCIRerankingEvaluator(SentenceEvaluator):
    """Inner-val graded nDCG evaluator. Matches train_modernbert_tomaarsen.py."""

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


def train_modernbert_for_fold(
    fold_idx: int,
    inner_train_qids: Sequence[str],
    inner_val_qids: Sequence[str],
    queries: Dict[str, Dict[str, Any]],
    query_text_by_qid: Dict[str, str],
    product_text_by_pid: Dict[str, str],
    args: argparse.Namespace,
) -> Tuple[CrossEncoder, str]:
    fold_dir = os.path.join(args.out_dir, f"fold_{fold_idx}")
    model_dir = os.path.join(fold_dir, "model")
    trainer_dir = os.path.join(fold_dir, "trainer")
    os.makedirs(fold_dir, exist_ok=True)

    set_all_seeds(args.seed + fold_idx)
    train_dataset = build_listwise_dataset(inner_train_qids, queries, query_text_by_qid, product_text_by_pid)
    if len(train_dataset) == 0:
        raise ValueError(f"Fold {fold_idx} has no trainable query groups after filtering.")
    evaluator = GradedESCIRerankingEvaluator(
        inner_val_qids,
        queries,
        query_text_by_qid,
        product_text_by_pid,
        name="esci-val",
        batch_size=args.prediction_batch_size,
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
            model_name="ModernBERT-base trained on Amazon ESCI fold",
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
            run_name=f"true-cv-modernbert-fold-{fold_idx}",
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


def predict_scores_for_fold(
    model: CrossEncoder,
    eval_qids: Sequence[str],
    query_candidates: Dict[str, Tuple[List[str], Dict[str, str]]],
    query_text_by_qid: Dict[str, str],
    product_text_by_pid: Dict[str, str],
    batch_size: int,
) -> Dict[str, Dict[str, float]]:
    scores_by_qid: Dict[str, Dict[str, float]] = defaultdict(dict)
    pairs: List[List[str]] = []
    pair_index: List[Tuple[str, str]] = []
    chunk_size = max(batch_size * 32, 1024)
    total_pairs = sum(len(query_candidates[qid][0]) for qid in eval_qids)
    progress = tqdm(total=total_pairs, desc="  ModernBERT prediction")

    def flush() -> None:
        nonlocal pairs, pair_index
        if not pairs:
            return
        raw_scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        for (qid, pid), score in zip(pair_index, raw_scores):
            scores_by_qid[qid][pid] = float(score)
        progress.update(len(pairs))
        pairs = []
        pair_index = []

    for qid in eval_qids:
        for pid in query_candidates[qid][0]:
            pairs.append([query_text_by_qid[qid], product_text_by_pid.get(pid, "")])
            pair_index.append((qid, pid))
            if len(pairs) >= chunk_size:
                flush()
    flush()
    progress.close()
    return scores_by_qid


def random_query_metrics(
    candidate_ids: Sequence[str],
    label_of: Dict[str, str],
    n_runs: int,
    rng: np.random.Generator,
) -> Optional[Dict[str, float]]:
    """Mean metrics over n_runs random shuffles of the same candidate list."""
    totals = {metric: 0.0 for metric in METRICS}
    for _ in range(n_runs):
        scores = rng.random(len(candidate_ids))
        score_of = {pid: float(s) for pid, s in zip(candidate_ids, scores)}
        metrics = evaluate_query(candidate_ids, label_of, score_of)
        if metrics is None:
            return None
        for metric in METRICS:
            totals[metric] += metrics[metric]
    return {metric: totals[metric] / n_runs for metric in METRICS}


def evaluate_fold(
    fold_idx: int,
    eval_qids: Sequence[str],
    query_candidates: Dict[str, Tuple[List[str], Dict[str, str]]],
    query_tokens_by_qid: Dict[str, List[str]],
    bm25: BM25,
    modernbert_scores: Dict[str, Dict[str, float]],
    n_random_runs: int,
    random_seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    eval_pids = {pid for qid in eval_qids for pid in query_candidates[qid][0]}
    bm25.fit_idf(eval_pids)
    rng = np.random.default_rng(random_seed)

    bm25_values = {metric: [] for metric in METRICS}
    modernbert_values = {metric: [] for metric in METRICS}
    random_values = {metric: [] for metric in METRICS}

    for qid in tqdm(eval_qids, desc=f"  fold {fold_idx} metrics"):
        candidate_ids, label_of = query_candidates[qid]
        bm25_score_of = {pid: bm25.score(query_tokens_by_qid[qid], pid) for pid in candidate_ids}
        bm25_metrics = evaluate_query(candidate_ids, label_of, bm25_score_of)
        modernbert_metrics = evaluate_query(candidate_ids, label_of, modernbert_scores[qid])
        random_metrics = random_query_metrics(candidate_ids, label_of, n_random_runs, rng)
        if bm25_metrics is None or modernbert_metrics is None or random_metrics is None:
            continue

        for metric in METRICS:
            bm25_values[metric].append(bm25_metrics[metric])
            modernbert_values[metric].append(modernbert_metrics[metric])
            random_values[metric].append(random_metrics[metric])

    n_evaluated = len(bm25_values[METRICS[0]])
    if n_evaluated == 0:
        raise ValueError(f"Fold {fold_idx} has no evaluable outer held-out queries.")

    bm25_row = {"fold": fold_idx, "method": "bm25", "n_queries_evaluated": n_evaluated}
    modernbert_row = {"fold": fold_idx, "method": "modernbert", "n_queries_evaluated": n_evaluated}
    random_row = {"fold": fold_idx, "method": "random", "n_queries_evaluated": n_evaluated}
    diff_row = {"fold": fold_idx, "n_queries_evaluated": n_evaluated}

    for metric in METRICS:
        bm25_row[metric] = float(np.mean(bm25_values[metric]))
        modernbert_row[metric] = float(np.mean(modernbert_values[metric]))
        random_row[metric] = float(np.mean(random_values[metric]))
        diff_row[metric] = modernbert_row[metric] - bm25_row[metric]

    return bm25_row, modernbert_row, random_row, diff_row


def finite_or_none(value: Any) -> Optional[float]:
    value = float(value)
    return value if math.isfinite(value) else None


def summarize_cv(fold_metric_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    summary_rows = []
    summary_json = {}

    for metric in METRICS:
        random_scores = np.asarray([r[metric] for r in fold_metric_rows if r["method"] == "random"])
        bm25_scores = np.asarray([r[metric] for r in fold_metric_rows if r["method"] == "bm25"])
        modernbert_scores = np.asarray([r[metric] for r in fold_metric_rows if r["method"] == "modernbert"])

        mb_vs_bm25_diff = modernbert_scores - bm25_scores
        mb_vs_bm25 = stats.ttest_rel(modernbert_scores, bm25_scores)
        bm25_vs_random = stats.ttest_rel(bm25_scores, random_scores)
        mb_vs_random = stats.ttest_rel(modernbert_scores, random_scores)

        row = {
            "metric": metric,
            "random_mean": finite_or_none(np.mean(random_scores)),
            "random_variance": finite_or_none(np.var(random_scores, ddof=1)),
            "random_std": finite_or_none(np.std(random_scores, ddof=1)),
            "bm25_mean": finite_or_none(np.mean(bm25_scores)),
            "bm25_variance": finite_or_none(np.var(bm25_scores, ddof=1)),
            "bm25_std": finite_or_none(np.std(bm25_scores, ddof=1)),
            "modernbert_mean": finite_or_none(np.mean(modernbert_scores)),
            "modernbert_variance": finite_or_none(np.var(modernbert_scores, ddof=1)),
            "modernbert_std": finite_or_none(np.std(modernbert_scores, ddof=1)),
            "modernbert_minus_bm25_mean": finite_or_none(np.mean(mb_vs_bm25_diff)),
            "modernbert_minus_bm25_variance": finite_or_none(np.var(mb_vs_bm25_diff, ddof=1)),
            "modernbert_minus_bm25_std": finite_or_none(np.std(mb_vs_bm25_diff, ddof=1)),
            "modernbert_vs_bm25_t": finite_or_none(mb_vs_bm25.statistic),
            "modernbert_vs_bm25_p": finite_or_none(mb_vs_bm25.pvalue),
            "bm25_minus_random_mean": finite_or_none(np.mean(bm25_scores - random_scores)),
            "bm25_vs_random_t": finite_or_none(bm25_vs_random.statistic),
            "bm25_vs_random_p": finite_or_none(bm25_vs_random.pvalue),
            "modernbert_minus_random_mean": finite_or_none(np.mean(modernbert_scores - random_scores)),
            "modernbert_vs_random_t": finite_or_none(mb_vs_random.statistic),
            "modernbert_vs_random_p": finite_or_none(mb_vs_random.pvalue),
        }
        summary_rows.append(row)
        summary_json[metric] = {k: v for k, v in row.items() if k != "metric"}

    return summary_rows, summary_json


def write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.fp16:
        args.bf16 = False
    if not 0 < args.inner_val_fraction < 1:
        raise ValueError("--inner-val-fraction must be between 0 and 1.")
    set_all_seeds(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 88)
    print("True k-fold CV: BM25 vs ModernBERT")
    print(f"Base model: {args.base_model}")
    print(f"BM25: {BM25_CONFIG['config_id']} | {'+'.join(BM25_CONFIG['fields'])} | {BM25_CONFIG['pipeline']}")
    print(
        f"k={args.k_folds} | seed={args.seed} | max_queries={args.max_queries or 'all'} | "
        f"inner_val_fraction={args.inner_val_fraction}"
    )
    print("=" * 88)

    print("\n[1/5] Loading data")
    products, queries = load_combined(args.data_dir)
    products, queries, all_qids = subsample_queries(products, queries, args.max_queries, args.seed)

    print(f"\n[2/5] Preprocessing {'+'.join(BM25_CONFIG['fields'])} and queries")
    product_tokens_by_pid = {}
    product_text_by_pid = {}
    for pid, fields in tqdm(products.items(), desc="  products"):
        product_tokens_by_pid[pid] = product_tokens(fields)
        product_text_by_pid[pid] = product_text(fields)

    query_tokens_by_qid = {
        qid: preprocessed_tokens(queries[qid]["query"])
        for qid in tqdm(all_qids, desc="  queries")
    }
    query_text_by_qid = {qid: " ".join(tokens) for qid, tokens in query_tokens_by_qid.items()}
    query_candidates = {
        qid: (
            [cand["product_id"] for cand in queries[qid]["candidates"]],
            {cand["product_id"]: cand["label"] for cand in queries[qid]["candidates"]},
        )
        for qid in all_qids
    }

    bm25 = BM25(k1=args.k1, b=args.b, epsilon=args.epsilon)
    bm25.index_documents(product_tokens_by_pid)

    fold_metric_rows = []
    fold_difference_rows = []
    fold_model_dirs = []

    # fold only over train + test queries. validation was used earlier to pick
    # the input pipeline so it never appears in an eval fold; instead it is added
    # to every fold's training side as extra training data.
    cv_qids = [qid for qid in all_qids if not qid.startswith("validation_")]
    val_qids = [qid for qid in all_qids if qid.startswith("validation_")]

    print(
        f"\n[3/5] Running {args.k_folds} folds over {len(cv_qids)} train+test queries "
        f"(+{len(val_qids)} validation queries added to every training side)"
    )
    kfold = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
    for fold_idx, (train_idx, eval_idx) in enumerate(kfold.split(cv_qids), start=1):
        eval_qids = [cv_qids[i] for i in eval_idx]
        outer_train_qids = [cv_qids[i] for i in train_idx]
        # inner train/val comes only from the train+test training side so early
        # stopping uses the same distribution as the eval fold
        inner_train_qids, inner_val_qids = split_inner_train_val(
            outer_train_qids,
            args.inner_val_fraction,
            args.seed + fold_idx,
        )
        # validation queries are extra training data only; never eval, never early stopping
        inner_train_qids = inner_train_qids + val_qids

        print("\n" + "-" * 88)
        print(
            f"Fold {fold_idx}/{args.k_folds}: {len(inner_train_qids)} inner-train queries, "
            f"{len(inner_val_qids)} inner-val queries, {len(eval_qids)} outer held-out queries"
        )

        model, model_dir = train_modernbert_for_fold(
            fold_idx,
            inner_train_qids,
            inner_val_qids,
            queries,
            query_text_by_qid,
            product_text_by_pid,
            args,
        )
        fold_model_dirs.append(model_dir)

        modernbert_scores = predict_scores_for_fold(
            model,
            eval_qids,
            query_candidates,
            query_text_by_qid,
            product_text_by_pid,
            args.prediction_batch_size,
        )
        bm25_row, modernbert_row, random_row, diff_row = evaluate_fold(
            fold_idx,
            eval_qids,
            query_candidates,
            query_tokens_by_qid,
            bm25,
            modernbert_scores,
            args.random_runs,
            args.seed + fold_idx,
        )
        fold_metric_rows.extend([bm25_row, modernbert_row, random_row])
        fold_difference_rows.append(diff_row)

        print(
            f"  graded_nDCG@10: random={random_row['graded_nDCG@10']:.6f}, "
            f"BM25={bm25_row['graded_nDCG@10']:.6f}, "
            f"ModernBERT={modernbert_row['graded_nDCG@10']:.6f}"
        )

        del model, modernbert_scores
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n[4/5] Computing summary statistics")
    summary_rows, summary_json = summarize_cv(fold_metric_rows)

    print("\n[5/5] Saving outputs")
    fold_metrics_path = os.path.join(args.out_dir, "fold_metrics.csv")
    fold_differences_path = os.path.join(args.out_dir, "fold_differences.csv")
    summary_csv_path = os.path.join(args.out_dir, "cv_summary.csv")
    summary_json_path = os.path.join(args.out_dir, "cv_summary.json")

    write_csv(fold_metrics_path, ["fold", "method", "n_queries_evaluated"] + METRICS, fold_metric_rows)
    write_csv(fold_differences_path, ["fold", "n_queries_evaluated"] + METRICS, fold_difference_rows)
    write_csv(summary_csv_path, list(summary_rows[0].keys()), summary_rows)

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "analysis_type": "true k-fold cross-validation",
                "gain_mapping": (
                    "official ESCI / KDD Cup 2022 Task 1 graded gains "
                    "(Exact=1.0, Substitute=0.1, Complement=0.01, Irrelevant=0.0). "
                    "These gains are used for nDCG and as ModernBERT training labels. "
                    "MRR/Recall/MAP treat any non-Irrelevant label as relevant. "
                    "binary_* metrics are unchanged."
                ),
                "true_cv_statement": (
                    "ModernBERT is retrained from the pretrained base model separately for each fold."
                ),
                "early_stopping_statement": (
                    "For each outer fold, early stopping uses an inner validation split from the "
                    "outer training-side queries. The outer held-out fold is used only for final "
                    "fold evaluation."
                ),
                "fold_composition_statement": (
                    "Folds are formed over train+test queries only. All validation queries are "
                    "added to every fold's inner-training set as extra training data; they never "
                    "appear in an evaluation fold or in the inner-validation (early-stopping) set, "
                    "because validation was used to choose the input setup."
                ),
                "random_baseline_statement": (
                    "A random-ranking baseline is evaluated on exactly the same held-out fold as "
                    f"BM25 and ModernBERT. Each held-out query's candidate list is shuffled "
                    f"{args.random_runs} times and its metrics are averaged. The fold-to-fold "
                    "standard deviation of this baseline indicates whether the random score level "
                    "is stable across query splits."
                ),
                "ttest_warning": (
                    f"Each paired Student's t-test (ModernBERT vs BM25, BM25 vs random, ModernBERT "
                    f"vs random) uses only {args.k_folds} fold-level paired differences and should "
                    "be interpreted cautiously."
                ),
                "k_folds": args.k_folds,
                "seed": args.seed,
                "random_runs": args.random_runs,
                "number_of_cv_queries_train_test": len(cv_qids),
                "number_of_validation_queries_added_to_training": len(val_qids),
                "model_base_name": args.base_model,
                "fold_model_dirs": fold_model_dirs,
                "inner_validation_fraction": args.inner_val_fraction,
                "bm25_config_used": {
                    "config_id": BM25_CONFIG["config_id"],
                    "fields": list(BM25_CONFIG["fields"]),
                    "preprocessing": BM25_CONFIG["pipeline"],
                    "idf_fitting": (
                        "For each outer fold, BM25 IDF and average document length are fitted "
                        "on the candidate products of that outer held-out fold (the collection "
                        "being ranked). This matches the original BM25 experiment, in which IDF "
                        "was estimated from the split being evaluated. No relevance labels are "
                        "used; IDF depends only on product text."
                    ),
                    "k1": args.k1,
                    "b": args.b,
                    "epsilon": args.epsilon,
                },
                "training_hyperparameters": {
                    "num_epochs": args.num_epochs,
                    "train_batch_size": args.train_batch_size,
                    "mini_batch_size": args.mini_batch_size,
                    "learning_rate": args.learning_rate,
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
                "metrics": summary_json,
            },
            f,
            indent=2,
            allow_nan=False,
        )

    print("\nSaved:")
    for path in (fold_metrics_path, fold_differences_path, summary_csv_path, summary_json_path):
        print(f"  {path}")
    print(f"\nWarning: only {args.k_folds} folds; interpret paired t-test p-values cautiously.")


if __name__ == "__main__":
    main()
