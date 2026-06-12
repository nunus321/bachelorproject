# Bachelor project code

This folder has the Python scripts I used for the experiments in the thesis.
The project compares BM25, ModernBERT, and a hybrid reranker on the Amazon
ESCI Shopping Queries dataset and on WANDS.

Most of the scripts import the helper file `text_preproc.py` for shared text
cleaning and tokenization, so this file should always sit in the same folder
as the script being run.

## What you need before running anything

- Python 3.10 or newer.
- The packages I used during the project. The main ones are: `numpy`,
  `pandas`, `scikit-learn`, `scipy`, `torch`, `sentence-transformers`,
  `transformers`, `datasets`, `nltk`, `ftfy`, `unidecode`, `matplotlib` and
  `tqdm`.
- A GPU is needed for training and for ModernBERT inference. BM25 and the
  significance scripts run fine on CPU.
- The Amazon ESCI dataset. The first script below downloads it
  automatically from HuggingFace.
- The WANDS dataset, which is downloaded from the official Wayfair WANDS
  GitHub repository. Only the three CSV files `product.csv`, `query.csv` and
  `label.csv` are needed. Place them in `./data/WANDS/`.

## Order to run the scripts

The order below follows the same path as the thesis: first the data is
prepared, then the BM25 pipeline is selected, then ModernBERT is trained, then
the hybrid is selected, and finally everything is evaluated on the held-out
test data and on WANDS.

### 1. Build the ESCI data splits

```
python build_esci_english_splits.py
```

This reads the official ESCI dataset, keeps only the rows with
`product_locale == "us"` and `small_version == 1`, and writes three parquet
files to `./data/esci_english_splits/`: `train.parquet`, `validation.parquet`,
and `test.parquet`. All the later scripts read these files.

### 2. Find the best BM25 pipeline

```
python bm25-find-best-pipeline.py
```

Tries different combinations of text fields and preprocessing steps on the
validation split and reports which BM25 pipeline gives the highest graded
nDCG. The one used in the thesis is `F21_C0108` (`title + brand + color` with
attribute normalization, lowercasing, ASCII folding, punctuation cleanup,
unit normalization, tokenization and stemming).

### 3. Find the best ModernBERT pipeline and train the final model

```
python modernbert-find-best-pipeline-test.py
```

Searches for the best input pipeline for ModernBERT using successive halving.
In the final round, the winning pipeline is trained fully with early stopping
and the trained model is saved to disk. This trained model is the one used in
section 6.1.2 of the thesis, in the hybrid weight selection step, and in the
WANDS evaluation.

The pipeline used in the thesis is `P2_light_norm_high_signal`
(`title + brand + color + bullet_points` with clean text, unit normalization
and ASCII folding).

### 4. Train ModernBERT on the BM25-selected pipeline

```
python "train_modernbert_tomaarsen(best_bm25_pipeline).py"
```

This trains a separate ModernBERT model using the BM25-selected pipeline, so
that BM25 and ModernBERT see exactly the same input. This is the model used
in section 6.1.1 of the thesis (the controlled comparison where both methods
share the same input). The model is saved under `./models/`. Training takes
several hours on a single GPU.

### 5. Select the hybrid weight

```
python select_hybrid_bm25_modernbert.py --modernbert-path <path to the trained ModernBERT>
```

Combines BM25 (BM25-selected pipeline) and ModernBERT (ModernBERT-selected
pipeline) scores using a weighted sum, picks the weight that gives the highest
graded nDCG on the validation split, and writes `hybrid_config.json` and a
test report. The selected weight in the thesis is alpha = 0.96. The
`--modernbert-path` is the model directory saved by step 3.

### 6. Cross-validation on ESCI

These scripts run 5-fold cross-validation on the train and test queries. All
three use the same folds so the per-fold numbers can be compared directly.

```
python "cv_compare_bm25_modernbert(bestBM25Pipeline).py"
python "cv_eval_fixed_modernbert_hybrid(bestModernBERTPipeline).py" --modernbert-path <model path>
python "cv_eval_bm25(bestModernBERTPipeline).py"
```

The first one compares BM25 and ModernBERT when both use the BM25-selected
pipeline. The second one compares BM25, ModernBERT and the hybrid when each
method uses its own selected pipeline. The third one runs BM25 with the
ModernBERT-selected pipeline as an extra ablation. Each script writes
`fold_metrics.csv` and `cv_summary.csv` to its output folder.

### 7. WANDS out-of-domain evaluation

```
python "eval_wands_rerankers(bestBM25Pipeline).py" --wands-dir ./data/WANDS --modernbert-path <model path>
python "eval_wands_rerankers(bestModernBERTPipeline).py" --wands-dir ./data/WANDS --modernbert-path <model path>
```

These score BM25, ModernBERT, the hybrid, and a random baseline on the WANDS
dataset using the BM25-selected and ModernBERT-selected setups. Each script
writes `metrics.json`, `metrics_summary.csv`, `per_query_metrics.csv` and a
few other files to its output folder.

### 8. WANDS query-level significance tests

```
python "wands_significance(bestBM25Pipeline).py" --per-query-metrics <path to per_query_metrics.csv>
python "wands_significance(bestModernBERTPipeline).py" --per-query-metrics <path to per_query_metrics.csv>
```

These read the `per_query_metrics.csv` file from the WANDS evaluators and run
a paired Student's t-test on the per-query nDCG differences between systems.
They report mean difference, t-statistic and p-value for each comparison.

The script `wands_significance.py` is an older version with the same idea and
is kept for reference.

### 9. Q-Q plots for the t-test assumption check

```
python wands_qq_plots.py
```

Reads the WANDS `per_query_metrics.csv` file and writes histograms and Q-Q
plots of the per-query nDCG differences. I use these plots in the thesis to
visually check whether the paired differences look approximately normal. The
output PNG files go to `./runs/wands_qq_plots/`.

## Helper and reference scripts

These were useful during the project but are not part of the main pipeline.

- `text_preproc.py` is the shared preprocessing module imported by most other
  scripts (cleaning, ASCII folding, unit normalization, stemming and so on).
- `analyze_esci_us_split.py` reports counts and label distributions for the
  ESCI US split.
- `analyze_tokens_v3(pointwise input).py` reports token-level statistics on
  the ESCI splits.
- `bm25_test_us_vespa_like_title_description.py` runs BM25 in the same setup
  used by the Vespa blog post (title + description, US locale, small_version
  1). I used it as a quick sanity check that the BM25 implementation behaves
  reasonably.
- `test_unit_and_attribute_patterns.py` contains tests for the regex patterns
  in `text_preproc.py`.

## Where results are written

By default each script writes its output to a folder under `./runs/`. The
folder name includes the script name so it is easy to tell which numbers came
from which script. The cross-validation scripts also save the per-fold
ModernBERT models under `fold_<i>/model/`, but those folders are large and
were not included in the handed-in code.

## A note on the parentheses in some file names

A few scripts have parentheses in the file name, for example
`cv_eval_bm25(bestModernBERTPipeline).py`. I did this so the script name
shows which input pipeline it uses. On the command line the name needs to be
quoted:

```
python "cv_eval_bm25(bestModernBERTPipeline).py"
```

## Folder layout used by the scripts

```
data/
  esci_english_splits/        ESCI splits made by build_esci_english_splits.py
  WANDS/                      product.csv, query.csv, label.csv from WANDS

models/                       trained ModernBERT models
runs/                         output folders for the experiments
logs/                         log files
```

The folders are created automatically when the scripts are run.
