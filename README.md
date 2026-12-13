# The Impact of Data Quality on Progressive Entity Matching: An Experimental Evaluation of Noise, Missing Values, and Matching Performance

**Author:** Ashish Chandra Padala  
**Institution:** Western University  
**Department:** Computer Science

## 1. Project Overview

This project experimentally investigates how data quality affects progressive entity matching using the Abt-Buy product matching benchmark dataset.

The experiments examine the effects of missing values, spelling noise, and combined data corruption on matching performance. Additional experiments evaluate token-based blocking, text normalization, alternative similarity measures, and computational efficiency.

The primary evaluation metric is progressive recall, measured at 1%, 5%, 10%, 20%, 50%, and 100% of ranked candidate pairs examined.

The project also uses multiple random seeds to evaluate the consistency of corruption-related results.

## 2. Dataset

The project uses the Abt-Buy benchmark dataset.

Original files:

- `Abt.csv`
- `Buy.csv`
- `abt_buy_perfectMapping.csv`

The ground-truth mapping is used to evaluate matching recall.

The original data is located in:

`datasets/original/Abt-Buy/`

Artificially corrupted datasets are stored in:

`datasets/corrupted/`

The original dataset contains 1,081 Abt records and 1,092 Buy records, producing 1,180,452 possible cross-dataset record pairs. The ground-truth mapping contains 1,097 known matches.

## 3. Project Structure

```text
Progressive-Entity-Matching/
│
├── datasets/
│   ├── original/
│   └── corrupted/
│
├── src/
│   ├── corruption/
│   ├── data_cleaning/
│   ├── evaluation/
│   └── matching/
│
├── results/
│   ├── figures/
│   └── tables/
│
├── references/
├── paper/
├── logs/
├── run_all_experiments.py
├── requirements.txt
└── README.md
```

## 4. Requirements and Installation

The experiments use Python 3.11.

The principal dependencies are:

- pandas
- NumPy
- RapidFuzz
- Matplotlib
- scikit-learn
- SciPy
- seaborn

The tested package versions are specified in `requirements.txt`.

Create and activate a virtual environment if necessary:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Verify the installation:

```bash
pip check
```

## 5. Running the Experiments

From the project root, execute:

```bash
python run_all_experiments.py
```

The experiment runner executes the project scripts in sequence, including:

1. Corrupted dataset generation.
2. Original exhaustive baseline matching.
3. Corruption-specific matching and recall evaluation.
4. Multiple-seed experiments.
5. Alternative similarity experiments.
6. Similarity-method comparison.
7. Token-based blocking.
8. Text normalization.
9. Figure generation.
10. Runtime and memory profiling.

Generated result tables are saved in:

`results/tables/`

Generated figures are saved in:

`results/figures/`

The experiment runner may overwrite previously generated result files. Run it from the project root with the required original dataset files available.

## 6. Experimental Methods

### 6.1 Exhaustive Baseline Matching

The exhaustive baseline compares all possible cross-dataset record pairs using RapidFuzz similarity measures.

The default similarity method is `token_sort_ratio`.

Name and description similarity scores are averaged when the corresponding fields are available. Missing fields are excluded from the average; if both fields are unavailable, the similarity score is zero.

All pairs are ranked in descending order of similarity.

### 6.2 Data Corruption

Three corruption conditions are evaluated:

**Missing values:** Selected values are removed from product name and description fields.

**Spelling noise:** Adjacent unequal characters are transposed in selected product names.

**Combined corruption:** Missing-value corruption is applied first, followed by spelling noise on the remaining eligible non-missing names.

The corruption rates are 10%, 20%, and 30%.

### 6.3 Multiple Random Seeds

To examine variability due to random corruption, experiments use five random seeds:

- 42
- 123
- 2025
- 7
- 99

Each seed is evaluated across all three corruption conditions and all three corruption rates.

Progressive recall is calculated at six checkpoints. The results are summarized using the mean and sample standard deviation across the five seeds.

This produces 45 seed-specific experiment runs for the default similarity method.

### 6.4 Alternative Similarity Method

The project compares two RapidFuzz similarity measures:

- `token_sort_ratio`
- `ratio`

Both methods use the same available name and description fields and the same averaging procedure.

The alternative `ratio` method is evaluated using the same five seeds, corruption conditions, corruption rates, and progressive recall checkpoints.

The results are compared to assess how similarity-method selection affects early match retrieval.

### 6.5 Token-Based Blocking

Candidate pairs are generated when records share at least one normalized product-name token of at least three characters.

The resulting candidate pairs are scored and ranked using the same token-sort similarity approach as the exhaustive baseline.

The blocking experiment evaluates candidate-space reduction and the proportion of ground-truth matches retained.

### 6.6 Text Normalization

Text normalization applies:

- Lowercase conversion.
- Punctuation removal.
- Whitespace normalization.

The experiment compares progressive recall before and after normalization.

### 6.7 Runtime and Memory Evaluation

The exhaustive baseline and token-based blocking methods are profiled separately using the original Abt-Buy dataset.

Both methods use `token_sort_ratio`.

The evaluation records:

- Execution time.
- Peak process memory.
- Number of evaluated candidate pairs.
- Candidate-pair reduction.

The measurements are collected in separate processes to provide independent peak-memory measurements.

### 6.8 Evaluation Metric

Progressive recall measures the proportion of ground-truth matches retrieved within the first specified percentage of ranked candidate pairs.

It is calculated as:

\[
\text{Recall}(k) =
\frac{\text{Ground-truth matches retrieved in top } k}
{\text{Total ground-truth matches}}
\]

The evaluation checkpoints are 1%, 5%, 10%, 20%, 50%, and 100% of ranked pairs.

Recall at 100% represents the result after examining the entire evaluated pair space. It does not represent classification accuracy.

## 7. Main Results

### 7.1 Data Quality

Missing values have a substantial negative effect on early progressive recall.

At 30% missing-value corruption, mean recall at the 1% checkpoint is approximately 45.10%.

Adjacent-character spelling noise has a smaller effect. At 30% spelling corruption, mean recall at the 1% checkpoint is approximately 73.84%.

Combined corruption produces the strongest degradation in the tested conditions. At 30% combined corruption, mean recall at the 1% checkpoint is approximately 44.87%.

### 7.2 Similarity Methods

Across the 54 matched experimental comparisons, `token_sort_ratio` achieves an average recall of 78.14%, compared with 75.83% for `ratio`.

The average difference is approximately 2.31 percentage points in favour of `token_sort_ratio`.

The token-sort method performs better in 45 comparisons, while the remaining nine comparisons are ties at the 100% checkpoint.

### 7.3 Blocking Performance

Token-based blocking reduces the candidate pair space by approximately 86.42%.

It retains 1,084 of the 1,097 ground-truth matches, corresponding to approximately 98.81% match retrieval.

Thirteen known matches are excluded during candidate generation.

### 7.4 Runtime and Memory

On the original Abt-Buy dataset, the profiling experiment reports:

| Measurement | Exhaustive | Blocking |
|---|---:|---:|
| Execution time | 15.08 seconds | 1.09 seconds |
| Peak memory | 528.84 MB | 180.16 MB |
| Candidate pairs | 1,180,452 | 160,302 |

In this profiling run, blocking reduces execution time and peak memory while evaluating substantially fewer candidate pairs.

These measurements represent the observed run on the experimental machine and should not be interpreted as universal performance guarantees.

### 7.5 Text Normalization

The tested text-normalization procedure does not improve early progressive recall compared with the original text representation.

## 8. Important Scope and Limitations

The exhaustive baseline ranks all possible cross-dataset record pairs. It is not a candidate-filtering algorithm.

The token-based blocking experiment is a simplified filtering approach based on shared product-name tokens.

The project does not implement the complete progressive entity matching framework described in the original research paper. In particular, it does not reproduce all of the original framework's filtering, scheduling, weighting, and matching components.

Other limitations include:
- Only one benchmark dataset, Abt-Buy, is evaluated.
- Spelling noise is limited to adjacent-character transpositions.
- Blocking can exclude genuine matches when records do not share product-name tokens.
- Evaluation focuses on progressive recall rather than precision, F1-score, or threshold-based classification.
- Runtime and memory measurements depend on the experimental environment.
The results should therefore be interpreted as an experimental evaluation of selected progressive matching techniques rather than a complete reproduction of the original framework.
