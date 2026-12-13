
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_DIR / "results" / "tables"
ORIGINAL_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"

RANDOM_SEEDS = [42, 123, 2025, 7, 99]
CORRUPTION_RATES = [10, 20, 30]
CONDITIONS = ["missing", "spelling", "combined"]

CHECKPOINTS = [0.01, 0.05, 0.10, 0.20, 0.50, 1.00]


def load_ground_truth():
    ground_truth = pd.read_csv(
        ORIGINAL_DIR / "abt_buy_perfectMapping.csv"
    )

    return set(
        zip(ground_truth["idAbt"], ground_truth["idBuy"])
    )


def evaluate_recall(predictions, true_pairs):
    total_matches = len(true_pairs)
    total_pairs = len(predictions)

    results = []

    for checkpoint in CHECKPOINTS:
        number_to_check = int(np.ceil(total_pairs * checkpoint))

        top_pairs = predictions.head(number_to_check)

        retrieved_matches = sum(
            (row.idAbt, row.idBuy) in true_pairs
            for row in top_pairs.itertuples(index=False)
        )

        recall = retrieved_matches / total_matches * 100

        results.append({
            "checkpoint": checkpoint,
            "pairs_examined": number_to_check,
            "matches_found": retrieved_matches,
            "recall_percent": recall
        })

    return results


def main():
    true_pairs = load_ground_truth()
    all_results = []

    total_runs = (
        len(RANDOM_SEEDS)
        * len(CONDITIONS)
        * len(CORRUPTION_RATES)
    )

    current_run = 0

    for condition in CONDITIONS:
        for rate in CORRUPTION_RATES:
            for seed in RANDOM_SEEDS:
                current_run += 1

                filename = (
                    f"baseline_{condition}_{rate}"
                    f"_seed{seed}_ratio.csv"
                )

                input_file = RESULTS_DIR / filename

                print(
                    f"Evaluating {current_run}/{total_runs}: "
                    f"{filename}"
                )

                if not input_file.exists():
                    raise FileNotFoundError(
                        f"Missing experiment result: {input_file}"
                    )

                predictions = pd.read_csv(input_file)

                recall_results = evaluate_recall(
                    predictions,
                    true_pairs
                )

                for result in recall_results:
                    all_results.append({
                        "method": "ratio",
                        "condition": condition,
                        "rate": rate,
                        "seed": seed,
                        **result
                    })

    raw_results = pd.DataFrame(all_results)

    raw_file = (
        RESULTS_DIR /
        "multiseed_progressive_recall_raw_ratio.csv"
    )

    raw_results.to_csv(raw_file, index=False)

    summary = (
        raw_results
        .groupby(["method", "condition", "rate", "checkpoint"])
        ["recall_percent"]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary = summary.rename(columns={
        "mean": "mean_recall_percent",
        "std": "std_recall_percentage_points"
    })

    summary_file = (
        RESULTS_DIR /
        "multiseed_progressive_recall_summary_ratio.csv"
    )

    summary.to_csv(summary_file, index=False)

    print("\nAlternative-method recall summary")
    print(summary.to_string(index=False))

    print("\nEvaluation completed.")
    print("Seed-level evaluations:", len(raw_results))
    print("Summary rows:", len(summary))
    print("Raw results saved to:", raw_file)
    print("Summary saved to:", summary_file)


if __name__ == "__main__":
    main()
