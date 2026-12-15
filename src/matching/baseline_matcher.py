
import pandas as pd
from pathlib import Path
from rapidfuzz import fuzz

PROJECT_DIR = Path(__file__).resolve().parents[2]

ORIGINAL_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"
CORRUPTED_DIR = PROJECT_DIR / "datasets" / "corrupted"
RESULTS_DIR = PROJECT_DIR / "results" / "tables"

SIMILARITY_METHODS = ["token_sort_ratio", "ratio"]


def load_datasets(condition="original", rate=None, seed=None):
    if condition == "original":
        abt_path = ORIGINAL_DIR / "Abt.csv"
        buy_path = ORIGINAL_DIR / "Buy.csv"
    else:
        if rate is None:
            raise ValueError("A corruption rate is required.")

        percentage = int(rate * 100)

        if seed is None:
            abt_path = CORRUPTED_DIR / f"Abt_{condition}_{percentage}.csv"
            buy_path = CORRUPTED_DIR / f"Buy_{condition}_{percentage}.csv"
        else:
            abt_path = (
                CORRUPTED_DIR /
                f"Abt_{condition}_{percentage}_seed{seed}.csv"
            )
            buy_path = (
                CORRUPTED_DIR /
                f"Buy_{condition}_{percentage}_seed{seed}.csv"
            )

    abt = pd.read_csv(abt_path, encoding="cp1252")
    buy = pd.read_csv(buy_path, encoding="cp1252")

    ground_truth = pd.read_csv(
        ORIGINAL_DIR / "abt_buy_perfectMapping.csv"
    )

    return abt, buy, ground_truth


def compare_text(value1, value2, similarity_method="token_sort_ratio"):
    if pd.isna(value1) or pd.isna(value2):
        return None

    text1 = str(value1)
    text2 = str(value2)

    if similarity_method == "token_sort_ratio":
        return fuzz.token_sort_ratio(text1, text2)

    if similarity_method == "ratio":
        return fuzz.ratio(text1, text2)

    raise ValueError(f"Unknown similarity method: {similarity_method}")


def calculate_similarity(
    abt_row,
    buy_row,
    similarity_method="token_sort_ratio",
    matching_fields=("name", "description")
):
    scores = []

    for field in matching_fields:
        field_score = compare_text(
            abt_row[field],
            buy_row[field],
            similarity_method
        )

        if field_score is not None:
            scores.append(field_score)

    if not scores:
        return 0

    return sum(scores) / len(scores)


def run_baseline(
    condition="original",
    rate=None,
    seed=None,
    similarity_method="token_sort_ratio",
    matching_fields=("name", "description")
):
    if similarity_method not in SIMILARITY_METHODS:
        raise ValueError(
            f"Similarity method must be one of {SIMILARITY_METHODS}"
        )

    if not matching_fields:
        raise ValueError("At least one matching field is required.")

    abt, buy, ground_truth = load_datasets(
        condition=condition,
        rate=rate,
        seed=seed
    )

    print("Condition:", condition)
    print("Rate:", rate)
    print("Seed:", seed)
    print("Similarity method:", similarity_method)
    print("Matching fields:", matching_fields)
    print("Abt records:", len(abt))
    print("Buy records:", len(buy))
    print("Ground-truth matches:", len(ground_truth))

    results = []

    for _, abt_row in abt.iterrows():
        for _, buy_row in buy.iterrows():
            score = calculate_similarity(
                abt_row,
                buy_row,
                similarity_method,
                matching_fields
            )

            results.append({
                "idAbt": abt_row["id"],
                "idBuy": buy_row["id"],
                "similarity": score
            })

    predictions = pd.DataFrame(results)

    predictions = predictions.sort_values(
        by="similarity",
        ascending=False
    ).reset_index(drop=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    method_suffix = (
        "" if similarity_method == "token_sort_ratio"
        else f"_{similarity_method}"
    )

    fields_suffix = (
        "" if tuple(matching_fields) == ("name", "description")
        else "_name_only" if tuple(matching_fields) == ("name",)
        else "_custom_fields"
    )

    if condition == "original":
        filename = (
            f"baseline{method_suffix}{fields_suffix}_ranked_pairs.csv"
        )
    elif seed is None:
        filename = (
            f"baseline_{condition}_{int(rate * 100)}"
            f"{method_suffix}{fields_suffix}.csv"
        )
    else:
        filename = (
            f"baseline_{condition}_{int(rate * 100)}"
            f"_seed{seed}{method_suffix}{fields_suffix}.csv"
        )

    output_file = RESULTS_DIR / filename
    predictions.to_csv(output_file, index=False)

    print("Candidate pairs:", len(predictions))
    print("Results saved to:", output_file)


if __name__ == "__main__":
    run_baseline()
