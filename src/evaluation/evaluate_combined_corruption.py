
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_DIR / "results" / "tables"
DATA_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"

CHECKPOINTS = [0.01, 0.05, 0.10, 0.20, 0.50, 1.00]


def main():
    ground_truth = pd.read_csv(
        DATA_DIR / "abt_buy_perfectMapping.csv"
    )

    true_pairs = set(
        zip(
            ground_truth["idAbt"].astype(str),
            ground_truth["idBuy"].astype(str)
        )
    )

    all_results = []

    for rate in [10, 20, 30]:
        filename = f"baseline_combined_{rate}.csv"

        predictions = pd.read_csv(
            RESULTS_DIR / filename
        )

        predictions["idAbt"] = predictions["idAbt"].astype(str)
        predictions["idBuy"] = predictions["idBuy"].astype(str)

        total_pairs = len(predictions)

        for checkpoint in CHECKPOINTS:
            cutoff = int(total_pairs * checkpoint)

            top_pairs = predictions.iloc[:cutoff]

            found_pairs = set(
                zip(
                    top_pairs["idAbt"],
                    top_pairs["idBuy"]
                )
            )

            true_positives = len(found_pairs & true_pairs)

            recall = true_positives / len(true_pairs)

            all_results.append({
                "combined_rate": rate,
                "checkpoint": f"{checkpoint:.0%}",
                "pairs_examined": cutoff,
                "true_matches_found": true_positives,
                "progressive_recall": recall
            })

    results_df = pd.DataFrame(all_results)

    output_file = (
        RESULTS_DIR / "combined_corruption_progressive_recall.csv"
    )

    results_df.to_csv(output_file, index=False)

    print("\nCOMBINED CORRUPTION: PROGRESSIVE RECALL")
    print("---------------------------------------")
    print(results_df.to_string(index=False))

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
