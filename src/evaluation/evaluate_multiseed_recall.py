
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_DIR / "results" / "tables"
DATA_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"

RANDOM_SEEDS = [42, 123, 2025, 7, 99]

CONDITIONS = [
    "missing",
    "spelling",
    "strong_spelling",
    "combined"
]

RATES = [10, 20, 30]

CHECKPOINTS = [0.01, 0.05, 0.10, 0.20, 0.50, 1.00]


def load_ground_truth():
    ground_truth = pd.read_csv(
        DATA_DIR / "abt_buy_perfectMapping.csv"
    )

    return set(
        zip(
            ground_truth["idAbt"].astype(str),
            ground_truth["idBuy"].astype(str)
        )
    )


def evaluate_one_file(filename, true_pairs, condition, rate, seed):
    predictions = pd.read_csv(RESULTS_DIR / filename)

    predictions["idAbt"] = predictions["idAbt"].astype(str)
    predictions["idBuy"] = predictions["idBuy"].astype(str)

    total_pairs = len(predictions)
    all_results = []

    for checkpoint in CHECKPOINTS:
        cutoff = int(total_pairs * checkpoint)
        top_pairs = predictions.iloc[:cutoff]

        found_pairs = set(
            zip(top_pairs["idAbt"], top_pairs["idBuy"])
        )

        true_positives = len(found_pairs & true_pairs)
        recall = true_positives / len(true_pairs)

        all_results.append({
            "condition": condition,
            "corruption_rate": rate,
            "seed": seed,
            "checkpoint": f"{checkpoint:.0%}",
            "pairs_examined": cutoff,
            "true_matches_found": true_positives,
            "progressive_recall": recall
        })

    return all_results


def main():
    true_pairs = load_ground_truth()
    all_results = []

    expected_experiments = (
        len(RANDOM_SEEDS) * len(CONDITIONS) * len(RATES)
    )

    print("MULTI-SEED RECALL EVALUATION")
    print("Expected experiments:", expected_experiments)

    for condition in CONDITIONS:
        for rate in RATES:
            for seed in RANDOM_SEEDS:
                filename = (
                    f"baseline_{condition}_{rate}_seed{seed}.csv"
                )

                filepath = RESULTS_DIR / filename

                if not filepath.exists():
                    raise FileNotFoundError(
                        f"Missing experiment result: {filepath}"
                    )

                print("Evaluating:", filename)

                results = evaluate_one_file(
                    filename,
                    true_pairs,
                    condition,
                    rate,
                    seed
                )

                all_results.extend(results)

    raw_df = pd.DataFrame(all_results)

    raw_output = (
        RESULTS_DIR / "multiseed_progressive_recall_raw.csv"
    )
    raw_df.to_csv(raw_output, index=False)

    # Calculate mean and sample standard deviation across seeds.
    summary_df = (
        raw_df
        .groupby(
            ["condition", "corruption_rate", "checkpoint"],
            sort=False
        )["progressive_recall"]
        .agg(
            mean_recall="mean",
            std_recall="std",
            number_of_seeds="count"
        )
        .reset_index()
    )

    summary_df["mean_recall_percent"] = (
        summary_df["mean_recall"] * 100
    )
    summary_df["std_recall_percentage_points"] = (
        summary_df["std_recall"] * 100
    )

    summary_output = (
        RESULTS_DIR / "multiseed_progressive_recall_summary.csv"
    )
    summary_df.to_csv(summary_output, index=False)

    print("\nMULTI-SEED RECALL SUMMARY")
    print("=========================")

    display_df = summary_df[
        [
            "condition",
            "corruption_rate",
            "checkpoint",
            "mean_recall_percent",
            "std_recall_percentage_points",
            "number_of_seeds"
        ]
    ].copy()

    display_df["mean_recall_percent"] = (
        display_df["mean_recall_percent"].round(2)
    )
    display_df["std_recall_percentage_points"] = (
        display_df["std_recall_percentage_points"].round(2)
    )

    print(display_df.to_string(index=False))

    print("\nFiles saved:")
    print(raw_output)
    print(summary_output)

    print("\nTotal seed-level evaluations:", len(raw_df))
    print("Total summary rows:", len(summary_df))


if __name__ == "__main__":
    main()
