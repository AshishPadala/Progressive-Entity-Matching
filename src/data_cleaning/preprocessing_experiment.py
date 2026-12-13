
import re
import pandas as pd
from pathlib import Path
from rapidfuzz import fuzz

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"
RESULTS_DIR = PROJECT_DIR / "results" / "tables"

CHECKPOINTS = [1, 5, 10, 20, 50, 100]


def load_datasets():
    abt = pd.read_csv(
        DATA_DIR / "Abt.csv",
        encoding="cp1252"
    )

    buy = pd.read_csv(
        DATA_DIR / "Buy.csv",
        encoding="cp1252"
    )

    ground_truth = pd.read_csv(
        DATA_DIR / "abt_buy_perfectMapping.csv"
    )

    return abt, buy, ground_truth


def normalize_text(value):
    """Normalize text while preserving missing values."""

    if pd.isna(value):
        return value

    value = str(value).lower()
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def calculate_similarity(row1, row2):
    scores = []

    for column in ["name", "description"]:

        value1 = row1[column]
        value2 = row2[column]

        if pd.notna(value1) and pd.notna(value2):
            scores.append(
                fuzz.token_sort_ratio(
                    str(value1),
                    str(value2)
                )
            )

    if not scores:
        return 0

    return sum(scores) / len(scores)


def rank_pairs(abt, buy):

    abt_records = abt.to_dict("records")
    buy_records = buy.to_dict("records")

    results = []

    for abt_row in abt_records:
        for buy_row in buy_records:

            score = calculate_similarity(
                abt_row,
                buy_row
            )

            results.append({
                "idAbt": abt_row["id"],
                "idBuy": buy_row["id"],
                "similarity": score
            })

    predictions = pd.DataFrame(results)

    predictions = predictions.sort_values(
        "similarity",
        ascending=False
    ).reset_index(drop=True)

    return predictions


def evaluate_recall(predictions, ground_truth, condition):

    true_pairs = set(
        zip(
            ground_truth["idAbt"].astype(str),
            ground_truth["idBuy"].astype(str)
        )
    )

    predictions["idAbt"] = predictions["idAbt"].astype(str)
    predictions["idBuy"] = predictions["idBuy"].astype(str)

    results = []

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

        matches_found = len(found_pairs & true_pairs)

        recall = matches_found / len(true_pairs)

        results.append({
            "condition": condition,
            "checkpoint": f"{checkpoint}%",
            "pairs_examined": number_to_check,
            "true_matches_found": matches_found,
            "progressive_recall": recall
        })

    return results


def run_experiment():

    abt, buy, ground_truth = load_datasets()

    print("PREPROCESSING EXPERIMENT")
    print("------------------------")
    print("Abt records:", len(abt))
    print("Buy records:", len(buy))

    print("\nRunning original data ranking...")

    original_predictions = rank_pairs(abt, buy)

    original_file = RESULTS_DIR / "preprocessing_original_ranked.csv"
    original_predictions.to_csv(original_file, index=False)

    print("\nApplying text normalization...")

    clean_abt = abt.copy()
    clean_buy = buy.copy()

    for column in ["name", "description"]:
        clean_abt[column] = clean_abt[column].apply(normalize_text)
        clean_buy[column] = clean_buy[column].apply(normalize_text)

    print("Running normalized data ranking...")

    clean_predictions = rank_pairs(clean_abt, clean_buy)

    clean_file = RESULTS_DIR / "preprocessing_normalized_ranked.csv"
    clean_predictions.to_csv(clean_file, index=False)

    results = []

    results.extend(
        evaluate_recall(
            original_predictions,
            ground_truth,
            "Original"
        )
    )

    results.extend(
        evaluate_recall(
            clean_predictions,
            ground_truth,
            "Normalized"
        )
    )

    summary = pd.DataFrame(results)

    summary_file = RESULTS_DIR / "preprocessing_comparison.csv"
    summary.to_csv(summary_file, index=False)

    print("\nPREPROCESSING COMPARISON")
    print("------------------------")
    print(summary.to_string(index=False))

    print("\nResults saved:")
    print(original_file)
    print(clean_file)
    print(summary_file)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_experiment()
