
import re
import pandas as pd
from pathlib import Path
from collections import defaultdict
from rapidfuzz import fuzz

PROJECT_DIR = Path(__file__).resolve().parents[2]

ORIGINAL_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"
RESULTS_DIR = PROJECT_DIR / "results" / "tables"

CHECKPOINTS = [1, 5, 10, 20, 50, 100]


def tokenize(value):
    """Convert a product name into normalized tokens."""
    if pd.isna(value):
        return set()

    tokens = re.findall(r"[a-z0-9]+", str(value).lower())

    return {
        token for token in tokens
        if len(token) >= 3
    }


def load_datasets():
    abt = pd.read_csv(
        ORIGINAL_DIR / "Abt.csv",
        encoding="cp1252"
    )

    buy = pd.read_csv(
        ORIGINAL_DIR / "Buy.csv",
        encoding="cp1252"
    )

    ground_truth = pd.read_csv(
        ORIGINAL_DIR / "abt_buy_perfectMapping.csv"
    )

    return abt, buy, ground_truth


def generate_candidates(abt, buy):
    """Generate pairs sharing at least one product-name token."""

    inverted_index = defaultdict(list)

    for _, buy_row in buy.iterrows():
        for token in tokenize(buy_row["name"]):
            inverted_index[token].append(buy_row["id"])

    buy_ids = set(buy["id"])

    candidates = set()

    for _, abt_row in abt.iterrows():

        abt_tokens = tokenize(abt_row["name"])

        for token in abt_tokens:
            for buy_id in inverted_index[token]:
                candidates.add((abt_row["id"], buy_id))

    return candidates


def calculate_similarity(abt_row, buy_row):
    scores = []

    for column in ["name", "description"]:

        value1 = abt_row[column]
        value2 = buy_row[column]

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


def run_blocking():

    abt, buy, ground_truth = load_datasets()

    print("TOKEN-BASED BLOCKING EXPERIMENT")
    print("--------------------------------")

    candidates = generate_candidates(abt, buy)

    total_possible = len(abt) * len(buy)

    print("Abt records:", len(abt))
    print("Buy records:", len(buy))
    print("Total possible pairs:", total_possible)
    print("Candidate pairs after blocking:", len(candidates))

    reduction = (
        1 - len(candidates) / total_possible
    ) * 100

    print(f"Candidate reduction: {reduction:.2f}%")

    abt_lookup = abt.set_index("id").to_dict("index")
    buy_lookup = buy.set_index("id").to_dict("index")

    results = []

    for id_abt, id_buy in candidates:

        score = calculate_similarity(
            abt_lookup[id_abt],
            buy_lookup[id_buy]
        )

        results.append({
            "idAbt": id_abt,
            "idBuy": id_buy,
            "similarity": score
        })

    predictions = pd.DataFrame(results)

    predictions = predictions.sort_values(
        "similarity",
        ascending=False
    ).reset_index(drop=True)

    output_file = RESULTS_DIR / "blocking_ranked_pairs.csv"
    predictions.to_csv(output_file, index=False)

    true_pairs = set(
        zip(
            ground_truth["idAbt"].astype(str),
            ground_truth["idBuy"].astype(str)
        )
    )

    results_summary = []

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

        matches_found = len(found_pairs & true_pairs)

        recall = matches_found / len(true_pairs)

        results_summary.append({
            "checkpoint": f"{checkpoint}%",
            "pairs_examined": number_to_check,
            "true_matches_found": matches_found,
            "progressive_recall": recall
        })

    summary = pd.DataFrame(results_summary)

    summary_file = RESULTS_DIR / "blocking_progressive_recall.csv"
    summary.to_csv(summary_file, index=False)

    print("\nPROGRESSIVE RECALL")
    print("------------------")
    print(summary.to_string(index=False))

    print("\nResults saved:")
    print(output_file)
    print(summary_file)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_blocking()
