
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
ORIGINAL_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"
RESULTS_DIR = PROJECT_DIR / "results" / "tables"

CHECKPOINTS = [1, 5, 10, 20, 50, 100]

ground_truth = pd.read_csv(
    ORIGINAL_DIR / "abt_buy_perfectMapping.csv"
)

true_pairs = set(
    zip(
        ground_truth["idAbt"].astype(str),
        ground_truth["idBuy"].astype(str)
    )
)

conditions = [
    ("original", None),
    ("missing", 10),
    ("missing", 20),
    ("missing", 30),
    ("spelling", 10),
    ("spelling", 20),
    ("spelling", 30),
    ("combined", 10),
    ("combined", 20),
    ("combined", 30),
]

all_results = []

for condition, rate in conditions:

    if condition == "original":
        filename = "baseline_ranked_pairs.csv"
        label = "Original"
    else:
        filename = f"baseline_{condition}_{rate}.csv"
        label = f"{condition.capitalize()} {rate}%"

    predictions = pd.read_csv(RESULTS_DIR / filename)

    predictions["idAbt"] = predictions["idAbt"].astype(str)
    predictions["idBuy"] = predictions["idBuy"].astype(str)

    for checkpoint in CHECKPOINTS:

        number_to_check = int(
            len(predictions) * checkpoint / 100
        )

        top_pairs = predictions.head(number_to_check)

        found_pairs = set(
            zip(
                top_pairs["idAbt"],
                top_pairs["idBuy"]
            )
        )

        true_matches_found = len(found_pairs & true_pairs)

        recall = true_matches_found / len(true_pairs)

        all_results.append({
            "condition": label,
            "checkpoint": f"{checkpoint}%",
            "pairs_examined": number_to_check,
            "true_matches_found": true_matches_found,
            "progressive_recall": recall
        })

results = pd.DataFrame(all_results)

output_file = RESULTS_DIR / "data_quality_comparison.csv"
results.to_csv(output_file, index=False)

print("\nDATA QUALITY COMPARISON")
print("-----------------------")
print(results.to_string(index=False))
print("\nResults saved to:", output_file)
