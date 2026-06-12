"""Make Q-Q plots and histograms of per-query nDCG differences on WANDS.

Reads per_query_metrics.csv from the WANDS evaluator and writes one figure
per comparison: histogram of D_i on the left, Q-Q plot vs Gaussian on the
right. Used as a visual check on the t-test assumptions for the thesis.
No tests are run here; see wands_significance for that.
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats


PAIRS: List[Tuple[str, str, str]] = [
    ("modernbert_modernbert_pipeline_name_features", "bm25_best_name_features",
     "ModernBERT - BM25"),
    ("hybrid_bm25_best_modernbert_best", "bm25_best_name_features",
     "Hybrid - BM25"),
    ("hybrid_bm25_best_modernbert_best", "modernbert_modernbert_pipeline_name_features",
     "Hybrid - ModernBERT"),
]

VARIANT = "ESCI_strict"
METRIC = "nDCG@All"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--per-query-metrics",
        default="./BestModernBERTPipeline_TestedOnWANDS_WithSignificance/"
                "runs/wands_eval_bestModernBERTPipeline/per_query_metrics.csv",
        help="Path to per_query_metrics.csv from the WANDS evaluator.",
    )
    p.add_argument(
        "--out-dir",
        default="./runs/wands_qq_plots",
        help="Directory for output PNGs.",
    )
    p.add_argument(
        "--variant", default=VARIANT,
        help="Gain variant (column prefix in per_query_metrics.csv).",
    )
    p.add_argument(
        "--metric", default=METRIC,
        help="nDCG cutoff (column suffix). Default: nDCG@All.",
    )
    return p.parse_args()


def panel_for_pair(ax_hist, ax_qq, d: np.ndarray, label: str, variant: str, metric: str) -> None:
    n = len(d)
    mean = float(d.mean())
    median = float(np.median(d))
    std = float(d.std(ddof=1))
    n_zero = int(np.sum(np.abs(d) <= 1e-12))

    # histogram of D_i
    ax_hist.hist(d, bins=40, color="#4C72B0", edgecolor="white")
    ax_hist.axvline(0.0, color="black", linestyle="--", linewidth=0.8, label="zero")
    ax_hist.axvline(mean, color="#C44E52", linestyle="-", linewidth=1.2,
                    label=f"mean = {mean:+.4f}")
    ax_hist.set_xlabel(f"per-query difference  D_i  ({label})")
    ax_hist.set_ylabel(f"count  (n = {n})")
    ax_hist.set_title(f"Histogram of per-query differences\n{variant} {metric}")
    ax_hist.legend(loc="upper left", fontsize=9)
    ax_hist.text(0.98, 0.95,
                 f"median = {median:+.4f}\nstd = {std:.4f}\nties at 0 = {n_zero}",
                 transform=ax_hist.transAxes, ha="right", va="top", fontsize=8,
                 family="monospace",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85,
                          edgecolor="lightgray"))

    # Q-Q plot vs Gaussian
    (osm, osr), (slope, intercept, r) = stats.probplot(d, dist="norm", plot=None)
    ax_qq.scatter(osm, osr, s=8, color="#4C72B0", alpha=0.7, edgecolor="none")
    line_x = np.array([osm.min(), osm.max()])
    ax_qq.plot(line_x, slope * line_x + intercept, color="#C44E52", linewidth=1.2,
               label="Gaussian fit")
    ax_qq.axhline(0.0, color="black", linewidth=0.5, alpha=0.4)
    ax_qq.set_xlabel("theoretical Gaussian quantiles")
    ax_qq.set_ylabel("empirical quantiles of  D_i")
    ax_qq.set_title(f"Q-Q plot vs Gaussian\n{label}")
    ax_qq.legend(loc="lower right", fontsize=9)
    ax_qq.text(0.02, 0.98, f"r$^2$ = {r ** 2:.4f}",
               transform=ax_qq.transAxes, ha="left", va="top", fontsize=9,
               family="monospace",
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85,
                        edgecolor="lightgray"))


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if not os.path.isfile(args.per_query_metrics):
        raise SystemExit(f"per_query_metrics.csv not found at {args.per_query_metrics}")

    col = f"{args.variant}_{args.metric}"
    df = pd.read_csv(args.per_query_metrics, usecols=["query_id", "model", col])
    df[col] = pd.to_numeric(df[col], errors="coerce")
    pivot = df.pivot_table(index="query_id", columns="model", values=col)

    # combined 3-row figure for the thesis
    fig, axes = plt.subplots(len(PAIRS), 2, figsize=(11, 3.6 * len(PAIRS)))
    for i, (sys_a, sys_b, label) in enumerate(PAIRS):
        if sys_a not in pivot.columns or sys_b not in pivot.columns:
            print(f"  skipping {label}: one of the systems is not in the input CSV")
            for ax in axes[i]:
                ax.axis("off")
            continue
        aligned = pivot[[sys_a, sys_b]].dropna()
        d = (aligned[sys_a] - aligned[sys_b]).to_numpy(dtype=np.float64)
        panel_for_pair(axes[i, 0], axes[i, 1], d, label, args.variant, args.metric)
        print(f"  {label}: n = {len(d)}, mean = {d.mean():+.6f}, std = {d.std(ddof=1):.6f}")

    fig.tight_layout()
    combined_path = os.path.join(args.out_dir, f"qq_combined_{args.variant}_{args.metric}.png")
    fig.savefig(combined_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {combined_path}")

    # also save one PNG per comparison
    for sys_a, sys_b, label in PAIRS:
        if sys_a not in pivot.columns or sys_b not in pivot.columns:
            continue
        aligned = pivot[[sys_a, sys_b]].dropna()
        d = (aligned[sys_a] - aligned[sys_b]).to_numpy(dtype=np.float64)

        fig, (ax_h, ax_q) = plt.subplots(1, 2, figsize=(11, 4.2))
        panel_for_pair(ax_h, ax_q, d, label, args.variant, args.metric)
        fig.tight_layout()
        slug = label.lower().replace(" - ", "_vs_").replace(" ", "_")
        out = os.path.join(args.out_dir, f"qq_{slug}_{args.variant}_{args.metric}.png")
        fig.savefig(out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
