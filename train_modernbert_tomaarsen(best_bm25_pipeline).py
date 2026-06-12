"""ModernBERT cross-encoder trained on Amazon ESCI using the BM25-best
preprocessing pipeline.

Adapted from Tom Aarsen's training_gooaq_lambda.py:
    https://github.com/huggingface/sentence-transformers/blob/main/
    examples/cross_encoder/training/rerankers/training_gooaq_lambda.py

ESCI-specific changes (kept minimal):
  - Source dataset is the local ESCI English splits in ./data/esci_english_splits/
    built by build_esci_english_splits.py. ESCI already provides labelled
    candidate lists, so we skip negative mining entirely.
  - Each training row is one query group: (query, [docs], [graded_gains]),
    which is the listwise input LambdaLoss expects.
  - Text representation matches the best BM25 grid pipeline F21_C0108
    (title + brand + color, attrs > lowercase > ascii_fold > hyphen_punct > units | TOK | stem),
    so BM25 and ModernBERT see the same text. This is the same pipeline used by
    cv_compare_bm25_modernbert.py, so single-run numbers from this script are
    comparable to the per-fold numbers from the CV script.
  - GradedESCIRerankingEvaluator computes graded nDCG@k with the official ESCI /
    KDD Cup 2022 Task 1 gain mapping (Exact=1.0, Substitute=0.1, Complement=0.01,
    Irrelevant=0.0). The same gains drive LambdaLoss training labels and nDCG.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import ndcg_score as sklearn_ndcg_score

from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderModelCardData
from sentence_transformers.cross_encoder.losses import LambdaLoss
from sentence_transformers.cross_encoder.trainer import CrossEncoderTrainer
from sentence_transformers.cross_encoder.training_args import CrossEncoderTrainingArguments
from sentence_transformers.evaluation import SentenceEvaluator
from transformers import EarlyStoppingCallback

import text_preproc as bp

logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
log = logging.getLogger("train_modernbert_tomaarsen")


# BM25-best text representation
# fields:   title + brand + color
# pipeline: normalize attrs, lowercase, ASCII fold, strip hyphens/punctuation,
#           normalize units, tokenize, stem

FIELDS = ("title", "brand", "color")

FIELD_TO_COLUMN = {
    "title": "product_title",
    "brand": "product_brand",
    "color": "product_color",
}


def bm25_preproc(text: str) -> str:
    """attrs > lowercase > ascii_fold > hyphen_punct > units | TOK | stem."""
    text = bp.normalize_attrs(bp.clean_text(text))
    text = text.lower()
    text = bp.ascii_fold(text)
    text = bp.PUNCT_RE.sub(" ", bp.MULTI_DASH_RE.sub(" ", text))
    text = bp.normalize_units(text)
    return " ".join(bp.STEMMER.stem(t) for t in bp.BASIC_TOKEN_RE.findall(text))


# small self-contained split loader

@dataclass
class ESCISplit:
    queries: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    products: Dict[str, Dict[str, str]] = field(default_factory=dict)


def load_split(parquet_path: str) -> ESCISplit:
    """Load one parquet split into (queries, products)."""
    log.info("Loading split from %s ...", parquet_path)
    df = pd.read_parquet(parquet_path)
    split = ESCISplit()

    for row in df.itertuples(index=False):
        pid = str(row.product_id)
        if pid not in split.products:
            split.products[pid] = {
                alias: bp.clean_text(getattr(row, col, ""))
                for alias, col in FIELD_TO_COLUMN.items()
            }
        qid = int(row.query_id)
        if qid not in split.queries:
            split.queries[qid] = {"query": bp.clean_text(row.query), "candidates": []}
        split.queries[qid]["candidates"].append(
            {"product_id": pid, "label": str(row.esci_label)}
        )

    log.info(
        "  %d queries, %d products, %d candidate rows",
        len(split.queries), len(split.products),
        sum(len(q["candidates"]) for q in split.queries.values()),
    )
    return split


def subsample_split(split: ESCISplit, max_queries: int, rng: np.random.RandomState) -> ESCISplit:
    """Keep a random subset of query groups (and only the products they reference)."""
    all_qids = list(split.queries.keys())
    if len(all_qids) <= max_queries:
        return split
    chosen = sorted(rng.choice(len(all_qids), size=max_queries, replace=False).tolist())
    chosen_qids = [all_qids[i] for i in chosen]
    sub = ESCISplit()
    for qid in chosen_qids:
        sub.queries[qid] = split.queries[qid]
        for cand in split.queries[qid]["candidates"]:
            pid = cand["product_id"]
            if pid not in sub.products and pid in split.products:
                sub.products[pid] = split.products[pid]
    log.info("  subsampled %d -> %d queries", len(all_qids), len(chosen_qids))
    return sub


# listwise dataset and graded nDCG evaluator (official ESCI gains)

def _format_qgroup(qgroup, products):
    query = bm25_preproc(qgroup["query"])
    docs, gains = [], []
    for cand in qgroup["candidates"]:
        product = products.get(cand["product_id"], {})
        docs.append(" ".join(filter(None, (bm25_preproc(product.get(f, "")) for f in FIELDS))))
        gains.append(float(bp.GRADED_GAINS.get(cand["label"], 0)))
    return query, docs, gains


def build_listwise_dataset(split: ESCISplit) -> Dataset:
    """ESCI split -> HF Dataset with (query, documents, labels) for LambdaLoss."""
    queries, docs_list, gains_list = [], [], []
    for qgroup in split.queries.values():
        q, d, g = _format_qgroup(qgroup, split.products)
        if len(d) >= 2 and sum(g) > 0:
            queries.append(q)
            docs_list.append(d)
            gains_list.append(g)
    return Dataset.from_dict({"query": queries, "documents": docs_list, "labels": gains_list})


class GradedESCIRerankingEvaluator(SentenceEvaluator):
    """Graded nDCG@{10, 20, All} over the full ESCI candidate list per query."""

    def __init__(self, split: ESCISplit, name: str, batch_size: int = 64):
        super().__init__()
        self.name = name
        self.batch_size = batch_size
        self.primary_metric = f"{name}_graded_ndcg@All"
        self.samples = []
        for qgroup in split.queries.values():
            q, d, g = _format_qgroup(qgroup, split.products)
            if len(d) >= 2 and sum(g) > 0:
                self.samples.append((q, d, g))

    def __call__(self, model, output_path=None, epoch=-1, steps=-1):
        ndcg10, ndcg20, ndcgall = [], [], []
        for query, docs, gains in self.samples:
            scores = model.predict([[query, d] for d in docs], batch_size=self.batch_size, show_progress_bar=False)
            y_true = np.asarray([gains], dtype=np.float64)
            y_score = np.asarray([np.asarray(scores, dtype=np.float64)])
            ndcg10.append(float(sklearn_ndcg_score(y_true, y_score, k=10)))
            ndcg20.append(float(sklearn_ndcg_score(y_true, y_score, k=20)))
            ndcgall.append(float(sklearn_ndcg_score(y_true, y_score)))
        metrics = {
            f"{self.name}_graded_ndcg@10": float(np.mean(ndcg10)),
            f"{self.name}_graded_ndcg@20": float(np.mean(ndcg20)),
            f"{self.name}_graded_ndcg@All": float(np.mean(ndcgall)),
        }
        logging.info("%s: %s", self.name, metrics)
        return metrics


def main():
    model_name = "answerdotai/ModernBERT-base"
    data_dir = "./data/esci_english_splits"

    train_batch_size = 2          # query groups per step (each row = one full list)
    mini_batch_size = 8           # LambdaLoss inner mini-batch (docs per forward pass)
    num_epochs = 1                # matches Tom Aarsen's original training_gooaq_lambda.py
    max_seq_len = 8192            # ModernBERT-base native max; effectively no truncation for ESCI

    # Set > 0 to subsample query groups for quick test runs.
    subsample_train_queries = 0
    subsample_val_queries = 0

    # 1. Load the cross-encoder.
    model = CrossEncoder(
        model_name,
        num_labels=1,
        max_length=max_seq_len,
        model_card_data=CrossEncoderModelCardData(
            language="en",
            license="apache-2.0",
            model_name="ModernBERT-base trained on Amazon ESCI (F21_C0108 text representation)",
        ),
    )
    log.info("Model max length: %d", model.max_length)
    log.info("Model num labels: %d", model.num_labels)

    # 2. Load the local ESCI splits (already labelled, no negative mining needed).
    train_split = load_split(os.path.join(data_dir, "train.parquet"))
    val_split = load_split(os.path.join(data_dir, "validation.parquet"))
    if subsample_train_queries or subsample_val_queries:
        rng = np.random.RandomState(12 + 1000)
        if subsample_train_queries:
            train_split = subsample_split(train_split, subsample_train_queries, rng)
        if subsample_val_queries:
            val_split = subsample_split(val_split, subsample_val_queries, rng)
    train_dataset = build_listwise_dataset(train_split)
    log.info("Training set: %s", train_dataset)

    # 3. LambdaLoss (listwise ranking).
    loss = LambdaLoss(model=model, mini_batch_size=mini_batch_size)

    # 4. Validation evaluator (graded nDCG over the full candidate list per query).
    evaluator = GradedESCIRerankingEvaluator(val_split, name="esci-val")
    evaluator(model)

    # 5. Training arguments.
    short_model_name = model_name.split("/")[-1] if "/" in model_name else model_name
    run_name = f"reranker-{short_model_name}-esci-F21_C0108-lambda"
    args = CrossEncoderTrainingArguments(
        output_dir=f"models/{run_name}",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=train_batch_size,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=False,
        bf16=True,
        dataloader_num_workers=4,
        load_best_model_at_end=True,
        metric_for_best_model="esci-val_graded_ndcg@All",
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=2,
        logging_steps=100,
        logging_first_step=True,
        run_name=run_name,
        seed=12,
    )

    # 6. Train.
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        loss=loss,
        evaluator=evaluator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )
    trainer.train()

    # 7. Evaluate the best model on validation, then on the held-out test split.
    evaluator(model)
    test_split = load_split(os.path.join(data_dir, "test.parquet"))
    GradedESCIRerankingEvaluator(test_split, name="esci-test")(model)

    # 8. Save the final model.
    final_output_dir = f"models/{run_name}/final"
    model.save_pretrained(final_output_dir)
    log.info("Saved final model -> %s", final_output_dir)


if __name__ == "__main__":
    main()
