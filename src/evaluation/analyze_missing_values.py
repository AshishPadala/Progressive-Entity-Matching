
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"
CORRUPTED_DIR = PROJECT_DIR / "datasets" / "corrupted"
OUTPUT_DIR = PROJECT_DIR / "results" / "tables"

RANDOM_SEEDS = [42, 123, 2025, 7, 99]
RATES = [10, 20, 30]


def load_ground_truth():
    ground_truth = pd.read_csv(
        DATA_DIR / "abt_buy_perfectMapping.csv"
    )

    ground_truth["idAbt"] = ground_truth["idAbt"].astype(str)
    ground_truth["idBuy"] = ground_truth["idBuy"].astype(str)

    return ground_truth


def load_corrupted_data(dataset, rate, seed):
    filename = (
        f"{dataset}_missing_{rate}_seed{seed}.csv"
    )

    return pd.read_csv(
        CORRUPTED_DIR / filename,
        dtype={"id": str}
    )


def analyze_one_experiment(ground_truth, rate, seed):
    abt = load_corrupted_data("Abt", rate, seed)
    buy = load_corrupted_data("Buy", rate, seed)

    abt["id"] = abt["id"].astype(str)
    buy["id"] = buy["id"].astype(str)

    abt_lookup = abt.set_index("id")
    buy_lookup = buy.set_index("id")

    results = []

    for _, pair in ground_truth.iterrows():
        abt_id = pair["idAbt"]
        buy_id = pair["idBuy"]

        abt_row = abt_lookup.loc[abt_id]
        buy_row = buy_lookup.loc[buy_id]

        name_available = (
            pd.notna(abt_row["name"])
            and pd.notna(buy_row["name"])
        )

        description_available = (
            pd.notna(abt_row["description"])
            and pd.notna(buy_row["description"])
        )

        if name_available and description_available:
            category = "both_fields_comparable"
        elif name_available:
            category = "name_only_comparable"
        elif description_available:
            category = "description_only_comparable"
        else:
            category = "neither_field_comparable"

        results.append({
            "corruption_rate": rate,
            "seed": seed,
            "abt_id": abt_id,
            "buy_id": buy_id,
            "name_comparable": name_available,
            "description_comparable": description_available,
            "category": category
        })

    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ground_truth = load_ground_truth()
    all_results = []

    for rate in RATES:
        for seed in RANDOM_SEEDS:
            print(
                f"Analyzing missing values: "
                f"{rate}% corruption, seed {seed}"
            )

            all_results.extend(
                analyze_one_experiment(
                    ground_truth, rate, seed
                )
            )

    raw_df = pd.DataFrame(all_results)

    raw_output = (
        OUTPUT_DIR / "missing_value_pair_analysis_raw.csv"
    )
    raw_df.to_csv(raw_output, index=False)

    seed_summary = (
        raw_df
        .groupby(
            ["corruption_rate", "seed", "category"]
        )
        .size()
        .reset_index(name="pair_count")
    )

    seed_summary["percentage"] = (
        seed_summary["pair_count"]
        / len(ground_truth)
        * 100
    )

    # Average percentages and calculate sample standard deviation
    # across the five random seeds.
    mean_summary = (
        seed_summary
        .groupby(
            ["corruption_rate", "category"]
        )["percentage"]
        .agg(
            mean="mean",
            std="std"
        )
        .reset_index()
    )

    summary_output = (
        OUTPUT_DIR / "missing_value_pair_analysis_summary.csv"
    )
    mean_summary.to_csv(summary_output, index=False)

    print("\nMISSING-VALUE ANALYSIS")
    print("======================")
    print(
        mean_summary.round(2).to_string(index=False)
    )

    print("\nFiles saved:")
    print(raw_output)
    print(summary_output)


if __name__ == "__main__":
    main()
