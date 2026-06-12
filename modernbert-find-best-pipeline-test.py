"""ModernBERT preprocessing pipeline search on Amazon ESCI.

How it works:
  - For each config we pick a subset of product fields (title, brand, ...)
    and an order of preprocessing steps (lowercase, ascii_fold, ...).
  - To keep the search small we pick at most k orderings per group of
    "number of active steps" (set with --k-per-group). Without this the
    orderings with many active steps would dominate, since they have many
    more permutations than orderings with few steps.
  - We then run successive halving: train every config for a small step
    budget, keep the top 1/eta by validation nDCG@All, train the survivors
    for a bigger budget, and repeat. The final budget of 0 means full
    training (epochs + early stopping). Only the final winner is evaluated
    on the test split.

The training setup matches train_modernbert_tomaarsen.py (CrossEncoder,
LambdaLoss, CrossEncoderTrainer, evaluator, early stopping). Preprocessing
and the official ESCI gain mapping come from text_preproc.py. Selection
metric is validation nDCG@All; nDCG@10 and @20 are saved too.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import ndcg_score as sklearn_ndcg_score

from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderModelCardData
from sentence_transformers.cross_encoder.losses import LambdaLoss
from sentence_transformers.cross_encoder.trainer import CrossEncoderTrainer
from sentence_transformers.cross_encoder.training_args import CrossEncoderTrainingArguments
from sentence_transformers.evaluation import SentenceEvaluator
from transformers import EarlyStoppingCallback

from githubfiles.text_preproc import (
    GRADED_GAINS,
    MULTI_DASH_RE,
    PUNCT_RE,
    ascii_fold,
    clean_text,
    normalize_attrs,
    normalize_units,
)

logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
log = logging.getLogger("modernbert_pipeline_search")

# alias -> parquet column
PRODUCT_FIELDS: List[Tuple[str, str]] = [
    ("title", "product_title"),
    ("brand", "product_brand"),
    ("description", "product_description"),
    ("bullet_points", "product_bullet_point"),
    ("color", "product_color"),
]
ALL_FIELDS = [alias for alias, _ in PRODUCT_FIELDS]
PREPROC_STEPS = ("lowercase", "ascii_fold", "hyphen_punct", "units", "attrs")


@dataclass(frozen=True)
class MBConfig:
    config_id: str
    fields: Tuple[str, ...]
    steps: Tuple[str, ...]  # ordered active preprocessing steps

    @property
    def n_active(self) -> int:
        return len(self.steps)

    @property
    def name(self) -> str:
        steps = ">".join(self.steps) if self.steps else "clean_only"
        return f"{'+'.join(self.fields)} | {steps}"


# search space sampling

def generate_configs(fields: Sequence[str], k_per_group: int, seed: int):
    """Pick at most k preprocessing orderings per group of "number of active steps",
    then pair each picked ordering with every non-empty field subset."""
    orderings_by_g: Dict[int, List[Tuple[str, ...]]] = defaultdict(list)
    for r in range(len(PREPROC_STEPS) + 1):
        for combo in combinations(PREPROC_STEPS, r):
            for perm in permutations(combo):
                orderings_by_g[r].append(perm)

    rng = np.random.RandomState(seed)
    sampled_orderings: List[Tuple[str, ...]] = []
    group_summary: Dict[str, Dict[str, int]] = {}
    for g in sorted(orderings_by_g):
        members = orderings_by_g[g]
        if len(members) <= k_per_group:
            chosen = members
        else:
            sel = sorted(rng.choice(len(members), size=k_per_group, replace=False))
            chosen = [members[i] for i in sel]
        group_summary[str(g)] = {"group_size": len(members), "sampled": len(chosen)}
        sampled_orderings.extend(chosen)

    field_subsets = [c for r in range(1, len(fields) + 1) for c in combinations(fields, r)]

    configs: List[MBConfig] = []
    idx = 0
    for o in sampled_orderings:
        for fs in field_subsets:
            configs.append(MBConfig(f"C{idx:04d}", tuple(fs), tuple(o)))
            idx += 1
    return configs, group_summary, len(field_subsets), len(sampled_orderings)


# text preprocessing (from text_preproc)

def preprocess_text(text: str, steps: Sequence[str]) -> str:
    text = clean_text(text)
    for s in steps:
        if s == "lowercase":
            text = text.lower()
        elif s == "ascii_fold":
            text = ascii_fold(text)
        elif s == "attrs":
            text = normalize_attrs(text)
        elif s == "units":
            text = normalize_units(text)
        elif s == "hyphen_punct":
            text = PUNCT_RE.sub(" ", MULTI_DASH_RE.sub(" ", text))
    return " ".join(text.split())


def build_caches(queries, products, cfg: MBConfig):
    product_text = {
        pid: " ".join(filter(None, (preprocess_text(f.get(a, ""), cfg.steps) for a in cfg.fields)))
        for pid, f in products.items()
    }
    query_text = {qid: preprocess_text(qg["query"], cfg.steps) for qid, qg in queries.items()}
    return product_text, query_text


def build_samples(queries, product_text, query_text):
    """One (query_text, [doc_texts], [gains]) per usable query group (>=2 candidates and at least one positive)."""
    samples = []
    for qid, qg in queries.items():
        cands = qg["candidates"]
        gains = [float(GRADED_GAINS.get(c["label"], 0)) for c in cands]
        if len(cands) >= 2 and sum(gains) > 0:
            docs = [product_text.get(c["product_id"], "") for c in cands]
            samples.append((query_text[qid], docs, gains))
    return samples


def build_listwise_dataset(samples) -> Dataset:
    return Dataset.from_dict({
        "query": [q for q, _, _ in samples],
        "documents": [d for _, d, _ in samples],
        "labels": [g for _, _, g in samples],
    })


# data loading

def load_split(path: str):
    log.info("Loading split: %s", path)
    df = pd.read_parquet(path)
    products: Dict[str, Dict[str, str]] = {}
    queries: Dict[int, Dict[str, Any]] = {}
    for row in df.itertuples(index=False):
        pid = str(row.product_id)
        if pid not in products:
            products[pid] = {a: clean_text(getattr(row, col, "")) for a, col in PRODUCT_FIELDS}
        qid = int(row.query_id)
        if qid not in queries:
            queries[qid] = {"query": clean_text(row.query), "candidates": []}
        queries[qid]["candidates"].append({"product_id": pid, "label": str(row.esci_label)})
    log.info("  %d queries, %d products", len(queries), len(products))
    return products, queries


def subsample_queries(queries, products, max_queries, seed):
    if max_queries <= 0 or len(queries) <= max_queries:
        return queries, products
    rng = np.random.RandomState(seed)
    keep = set(rng.choice(sorted(queries), size=max_queries, replace=False).tolist())
    queries = {qid: queries[qid] for qid in keep}
    needed = {c["product_id"] for q in queries.values() for c in q["candidates"]}
    products = {pid: products[pid] for pid in needed if pid in products}
    return queries, products


# validation evaluator (same metric as train_modernbert_tomaarsen.py)

class GradedESCIRerankingEvaluator(SentenceEvaluator):
    """Graded nDCG@10, @20 and @All over the full candidate list per query."""

    def __init__(self, samples, name, batch_size=64):
        super().__init__()
        self.samples = samples
        self.name = name
        self.batch_size = batch_size
        self.primary_metric = f"{name}_graded_ndcg@All"

    def __call__(self, model, output_path=None, epoch=-1, steps=-1):
        n10, n20, nall = [], [], []
        for query, docs, gains in self.samples:
            scores = model.predict([[query, d] for d in docs], batch_size=self.batch_size, show_progress_bar=False)
            y_true = np.asarray([gains], dtype=np.float64)
            y_score = np.asarray([np.asarray(scores, dtype=np.float64)])
            n10.append(float(sklearn_ndcg_score(y_true, y_score, k=10)))
            n20.append(float(sklearn_ndcg_score(y_true, y_score, k=20)))
            nall.append(float(sklearn_ndcg_score(y_true, y_score)))
        metrics = {
            f"{self.name}_graded_ndcg@10": float(np.mean(n10)),
            f"{self.name}_graded_ndcg@20": float(np.mean(n20)),
            f"{self.name}_graded_ndcg@All": float(np.mean(nall)),
        }
        logging.info("%s: %s", self.name, metrics)
        return metrics


# train one config for a step budget (budget <= 0 means full epochs)

def train_config(cfg, budget, train_samples, val_samples, args):
    train_dataset = build_listwise_dataset(train_samples)
    evaluator = GradedESCIRerankingEvaluator(val_samples, name="esci-val", batch_size=args.prediction_batch_size)
    model = CrossEncoder(
        args.base_model,
        num_labels=1,
        max_length=args.max_seq_len,
        model_card_data=CrossEncoderModelCardData(
            language="en", license="apache-2.0",
            model_name=f"ModernBERT-base ESCI {cfg.config_id}",
        ),
    )
    if budget > 0:
        max_steps = budget
        eval_steps = budget  # evaluate once, exactly at the budget step
    else:
        max_steps = -1
        eval_steps = args.eval_steps

    trainer_dir = os.path.join(args.out_dir, "trainer", cfg.config_id)
    shutil.rmtree(trainer_dir, ignore_errors=True)  # clean up anything left from a previous crashed run
    trainer = CrossEncoderTrainer(
        model=model,
        args=CrossEncoderTrainingArguments(
            output_dir=trainer_dir,
            max_steps=max_steps,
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
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=eval_steps,
            save_total_limit=1,
            logging_steps=100,
            logging_first_step=True,
            run_name=f"mb-pipeline-{cfg.config_id}",
            seed=args.seed,
            data_seed=args.seed,
        ),
        train_dataset=train_dataset,
        loss=LambdaLoss(model=model, mini_batch_size=args.mini_batch_size),
        evaluator=evaluator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    )
    trainer.train()
    metrics = evaluator(model)
    shutil.rmtree(trainer_dir, ignore_errors=True)  # drop checkpoints + optimizer state to save disk
    return model, metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Successive-halving search over ModernBERT input/preprocessing setups.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", default="./data/esci_english_splits")
    p.add_argument("--out-dir", default="./runs/modernbert_pipeline_search")
    p.add_argument("--base-model", default="answerdotai/ModernBERT-base")
    # search space + sampling
    p.add_argument("--k-per-group", type=int, default=2, help="Max orderings picked per group of #active steps.")
    p.add_argument("--max-configs", type=int, default=0, help="Optional cap on total configs (0 = all).")
    # successive halving
    p.add_argument("--budgets", type=int, nargs="+", default=[100, 200, 400, 800, 1500, 0],
                   help="max_steps for each round; the final 0 means full training with early stopping. "
                        "More rounds let you cut a large search space down to a few final trainings.")
    p.add_argument("--eta", type=int, default=3, help="Keep the top 1/eta of configs after each non-final round.")
    # training (defaults match train_modernbert_tomaarsen.py)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--num-epochs", type=float, default=1)
    p.add_argument("--train-batch-size", type=int, default=2)
    p.add_argument("--mini-batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--prediction-batch-size", type=int, default=64)
    p.add_argument("--eval-steps", type=int, default=250)
    p.add_argument("--early-stopping-patience", type=int, default=5)
    p.add_argument("--subsample-train-queries", type=int, default=0)
    p.add_argument("--subsample-val-queries", type=int, default=0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--no-test", action="store_true", help="Skip final test evaluation of the best config.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.fp16:
        args.bf16 = False
    os.makedirs(args.out_dir, exist_ok=True)

    configs, group_summary, n_field_subsets, n_preproc = generate_configs(ALL_FIELDS, args.k_per_group, args.seed)
    if args.max_configs > 0:
        configs = configs[:args.max_configs]
    log.info("%d preprocessing orderings x %d field subsets = %d configs",
             n_preproc, n_field_subsets, len(configs))

    train_products, train_queries = load_split(os.path.join(args.data_dir, "train.parquet"))
    val_products, val_queries = load_split(os.path.join(args.data_dir, "validation.parquet"))
    train_queries, train_products = subsample_queries(train_queries, train_products, args.subsample_train_queries, args.seed)
    val_queries, val_products = subsample_queries(val_queries, val_products, args.subsample_val_queries, args.seed + 1)

    best_model_dir = os.path.join(args.out_dir, "best_model")
    rows: List[Dict[str, Any]] = []
    survivors = list(configs)
    best_cfg = None
    round_metrics: Dict[str, Dict[str, float]] = {}
    n_rounds = len(args.budgets)

    for r, budget in enumerate(args.budgets):
        is_final = (r == n_rounds - 1)
        log.info("=" * 80)
        log.info("Round %d/%d | budget=%s | %d configs", r + 1, n_rounds,
                 budget if budget > 0 else "full", len(survivors))
        round_metrics = {}
        best_final_score = -1.0

        for j, cfg in enumerate(survivors, start=1):
            log.info("[R%d %d/%d] %s (%s)", r + 1, j, len(survivors), cfg.config_id, cfg.name)
            train_pt, train_qt = build_caches(train_queries, train_products, cfg)
            val_pt, val_qt = build_caches(val_queries, val_products, cfg)
            train_samples = build_samples(train_queries, train_pt, train_qt)
            val_samples = build_samples(val_queries, val_pt, val_qt)
            if not train_samples or not val_samples:
                raise ValueError(f"Config {cfg.config_id} produced no usable query groups.")

            model, metrics = train_config(cfg, budget, train_samples, val_samples, args)
            round_metrics[cfg.config_id] = metrics
            score = metrics["esci-val_graded_ndcg@All"]
            log.info("  %s val graded_nDCG@All = %.6f", cfg.config_id, score)

            if is_final and score > best_final_score:
                best_final_score = score
                best_cfg = cfg
                model.save_pretrained(best_model_dir)

            del model, train_pt, train_qt, val_pt, val_qt, train_samples, val_samples
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ranked = sorted(survivors, key=lambda c: round_metrics[c.config_id]["esci-val_graded_ndcg@All"], reverse=True)
        if is_final:
            survived_ids = {ranked[0].config_id}
            next_survivors = [ranked[0]]
        else:
            keep_n = max(1, math.ceil(len(survivors) / args.eta))
            next_survivors = ranked[:keep_n]
            survived_ids = {c.config_id for c in next_survivors}

        for cfg in survivors:
            m = round_metrics[cfg.config_id]
            rows.append({
                "config_id": cfg.config_id,
                "fields": "+".join(cfg.fields),
                "steps": ">".join(cfg.steps) if cfg.steps else "clean_only",
                "n_active_steps": cfg.n_active,
                "round": r + 1,
                "budget": budget if budget > 0 else "full",
                "val_graded_nDCG@All": m["esci-val_graded_ndcg@All"],
                "val_graded_nDCG@20": m["esci-val_graded_ndcg@20"],
                "val_graded_nDCG@10": m["esci-val_graded_ndcg@10"],
                "survived": cfg.config_id in survived_ids,
            })
        survivors = next_survivors

    if best_cfg is None:
        best_cfg = survivors[0]
    best_val = round_metrics[best_cfg.config_id]

    # Run the test set once on the winning config.
    # Also writes per-query and per-candidate CSVs for later error analysis.
    test_metrics = None
    if not args.no_test:
        test_products, test_queries = load_split(os.path.join(args.data_dir, "test.parquet"))
        test_pt, test_qt = build_caches(test_queries, test_products, best_cfg)
        model = CrossEncoder(best_model_dir, num_labels=1, max_length=args.max_seq_len)

        n10, n20, nall, per_query_rows, per_cand_rows = [], [], [], [], []
        for qid, qg in test_queries.items():
            cands = qg["candidates"]
            gains = [float(GRADED_GAINS.get(c["label"], 0)) for c in cands]
            if len(cands) < 2 or sum(gains) == 0:
                continue
            docs = [test_pt.get(c["product_id"], "") for c in cands]
            scores = np.asarray(model.predict(
                [[test_qt[qid], d] for d in docs],
                batch_size=args.prediction_batch_size, show_progress_bar=False,
            ), dtype=np.float64)
            y_true, y_score = np.asarray([gains]), np.asarray([scores])
            q10 = float(sklearn_ndcg_score(y_true, y_score, k=10))
            q20 = float(sklearn_ndcg_score(y_true, y_score, k=20))
            qall = float(sklearn_ndcg_score(y_true, y_score))
            n10.append(q10); n20.append(q20); nall.append(qall)

            per_query_rows.append({
                "query_id": qid, "query": qg["query"], "n_candidates": len(cands),
                "graded_nDCG@10": q10, "graded_nDCG@20": q20, "graded_nDCG@All": qall,
            })
            order = sorted(range(len(cands)), key=lambda i: (-scores[i], cands[i]["product_id"]))
            for rank, i in enumerate(order, start=1):
                per_cand_rows.append({
                    "query_id": qid, "product_id": cands[i]["product_id"], "rank": rank,
                    "score": float(scores[i]), "esci_label": cands[i]["label"],
                    "graded_gain": gains[i],
                    "product_title": test_products.get(cands[i]["product_id"], {}).get("title", ""),
                })

        pd.DataFrame(per_query_rows).to_csv(os.path.join(args.out_dir, "test_per_query.csv"), index=False)
        pd.DataFrame(per_cand_rows).to_csv(os.path.join(args.out_dir, "test_per_candidate.csv"), index=False)
        test_metrics = {
            "esci-test_graded_ndcg@10": float(np.mean(n10)),
            "esci-test_graded_ndcg@20": float(np.mean(n20)),
            "esci-test_graded_ndcg@All": float(np.mean(nall)),
        }
        log.info("Test (best=%s): %s", best_cfg.config_id, test_metrics)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # save outputs
    rounds_csv = os.path.join(args.out_dir, "search_rounds.csv")
    with open(rounds_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(args.out_dir, "search_settings.json"), "w", encoding="utf-8") as f:
        json.dump({
            "base_model": args.base_model,
            "gain_mapping": "official ESCI / KDD Cup 2022 Task 1 (Exact=1.0, Substitute=0.1, Complement=0.01, Irrelevant=0.0)",
            "selection_metric": "validation graded_nDCG@All",
            "search_space": {"fields": ALL_FIELDS, "preprocessing_steps": list(PREPROC_STEPS),
                             "n_field_subsets": n_field_subsets, "n_preproc_sampled": n_preproc,
                             "n_total_configs": len(configs),
                             "note": "every field subset is paired with every sampled preprocessing ordering"},
            "stratified_sampling": {"k_per_group": args.k_per_group, "groups": group_summary},
            "successive_halving": {"budgets": args.budgets, "eta": args.eta,
                                   "note": "budget is max_steps for that round; 0 means full epochs with early stopping; every round trains from scratch"},
            "seed": args.seed,
            "training_hyperparameters": {
                "learning_rate": args.learning_rate, "warmup_ratio": 0.1,
                "train_batch_size": args.train_batch_size, "mini_batch_size": args.mini_batch_size,
                "num_epochs": args.num_epochs, "max_seq_len": args.max_seq_len,
                "bf16": args.bf16, "fp16": args.fp16,
                "eval_steps": args.eval_steps, "early_stopping_patience": args.early_stopping_patience,
            },
        }, f, indent=2)

    with open(os.path.join(args.out_dir, "best_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "selected_by": "validation graded_nDCG@All",
            "test_used_for_selection": False,
            "config_id": best_cfg.config_id,
            "name": best_cfg.name,
            "fields": list(best_cfg.fields),
            "steps": list(best_cfg.steps),
            "n_active_steps": best_cfg.n_active,
            "validation_metrics": best_val,
            "test_metrics": test_metrics,
            "best_model_dir": best_model_dir,
        }, f, indent=2)

    print("\n" + "=" * 70)
    print(" ModernBERT pipeline search results")
    print("=" * 70)
    print(f" best config: {best_cfg.config_id}  ({best_cfg.name})")
    print(f" validation graded_nDCG@All: {best_val['esci-val_graded_ndcg@All']:.6f}")
    if test_metrics is not None:
        print(f" test       graded_nDCG@All: {test_metrics['esci-test_graded_ndcg@All']:.6f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
