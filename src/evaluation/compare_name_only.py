
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_DIR / "results" / "tables"
DATA_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"

CHECKPOINTS = [0.01, 0.05, 0.10, 0.20, 0.50, 1.00]


def calculate_progressive_recall(predictions, true_pairs, method):
    predictions = predictions.copy()

    predictions["idAbt"] = predictions["idAbt"].astype(str)
    predictions["idBuy"] = predictions["idBuy"].astype(str)

    total_pairs = len(predictions)
    total_matches = len(true_pairs)

    results = []

    for checkpoint in CHECKPOINTS:
        cutoff = int(total_pairs * checkpoint)

        top_pairs = predictions.iloc[:cutoff]

        found_pairs = set(
            zip(top_pairs["idAbt"], top_pairs["idBuy"])
        )

        true_positives = len(found_pairs & true_pairs)
        recall = true_positives / total_matches

        results.append({
            "method": method,
            "checkpoint": f"{checkpoint:.0%}",
            "pairs_examined": cutoff,
            "true_matches_found": true_positives,
            "progressive_recall": recall,
            "recall_percentage": recall * 100
        })

    return results


def main():
    print("\nNAME-ONLY VS NAME + DESCRIPTION")
    print("=" * 60)

    name_only_file = RESULTS_DIR / "baseline_name_only_ranked_pairs.csv"
    original_file = RESULTS_DIR / "baseline_ranked_pairs.csv"

    ground_truth_file = DATA_DIR / "abt_buy_perfectMapping.csv"

    name_only = pd.read_csv(name_only_file)
    original = pd.read_csv(original_file)
    ground_truth = pd.read_csv(ground_truth_file)

    true_pairs = set(
        zip(
            ground_truth["idAbt"].astype(str),
            ground_truth["idBuy"].astype(str)
        )
    )

    name_only_results = calculate_progressive_recall(
        name_only,
        true_pairs,
        "Name only"
    )

    original_results = calculate_progressive_recall(
        original,
        true_pairs,
        "Name + description"
    )

    comparison = pd.DataFrame(
        name_only_results + original_results
    )

    comparison = comparison[
        [
            "method",
            "checkpoint",
            "pairs_examined",
            "true_matches_found",
            "progressive_recall",
            "recall_percentage"
        ]
    ]

    output_file = RESULTS_DIR / "name_only_comparison.csv"
    comparison.to_csv(output_file, index=False)

    print("\nPROGRESSIVE RECALL COMPARISON")
    print("-" * 60)

    print(
        comparison.pivot(
            index="checkpoint",
            columns="method",
            values="recall_percentage"
        ).round(2).to_string()
    )

    print("\nDetailed results:")
    print(comparison.to_string(index=False))

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
