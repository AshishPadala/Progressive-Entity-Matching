
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

TOKEN_FILE = TABLES_DIR / "multiseed_progressive_recall_summary.csv"
RATIO_FILE = TABLES_DIR / "multiseed_progressive_recall_summary_ratio.csv"
OUTPUT_FILE = TABLES_DIR / "similarity_method_comparison.csv"


def main():
    token = pd.read_csv(TOKEN_FILE)
    ratio = pd.read_csv(RATIO_FILE)

    # Standardize column names.
    token = token.rename(columns={"corruption_rate": "rate"})

    columns = [
        "condition",
        "rate",
        "checkpoint",
        "mean_recall_percent",
        "std_recall_percentage_points",
    ]

    token = token[columns].copy()
    ratio = ratio[columns].copy()

    # Standardize corruption rates.
    for df in (token, ratio):
        df["condition"] = df["condition"].astype(str).str.strip()
        df["rate"] = pd.to_numeric(df["rate"], errors="raise")

    # Token-sort checkpoints are strings such as "1%".
    token["checkpoint_percent"] = (
        token["checkpoint"].astype(str).str.rstrip("%").astype(float)
    )

    # Ratio checkpoints are fractions such as 0.01.
    ratio["checkpoint_percent"] = (
        pd.to_numeric(ratio["checkpoint"], errors="raise") * 100
    )

    # Remove the original checkpoint columns and use the common scale.
    token = token.drop(columns=["checkpoint"])
    ratio = ratio.drop(columns=["checkpoint"])

    token = token.rename(
        columns={
            "mean_recall_percent": "token_sort_mean_recall",
            "std_recall_percentage_points": "token_sort_std",
        }
    )

    ratio = ratio.rename(
        columns={
            "mean_recall_percent": "ratio_mean_recall",
            "std_recall_percentage_points": "ratio_std",
        }
    )

    comparison = token.merge(
        ratio,
        on=["condition", "rate", "checkpoint_percent"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    # Ensure every expected condition/checkpoint has a counterpart.
    unmatched = comparison[comparison["_merge"] != "both"]

    if not unmatched.empty:
        print("Unmatched rows:")
        print(unmatched.to_string(index=False))
        raise ValueError("The two summary files do not contain matching experiment rows.")

    comparison = comparison.drop(columns=["_merge"])

    comparison["recall_difference"] = (
        comparison["token_sort_mean_recall"]
        - comparison["ratio_mean_recall"]
    )

    comparison["token_sort_wins"] = comparison["recall_difference"] > 0
    comparison["ratio_wins"] = comparison["recall_difference"] < 0
    comparison["tie"] = comparison["recall_difference"] == 0

    comparison = comparison.sort_values(
        ["condition", "rate", "checkpoint_percent"]
    ).reset_index(drop=True)

    comparison.to_csv(OUTPUT_FILE, index=False)

    print("\nSIMILARITY METHOD COMPARISON")
    print("=" * 100)

    print(
        comparison[
            [
                "condition",
                "rate",
                "checkpoint_percent",
                "token_sort_mean_recall",
                "ratio_mean_recall",
                "recall_difference",
            ]
        ].round(2).to_string(index=False)
    )

    print("\nOVERALL SUMMARY")
    print("=" * 100)

    print("Matched comparison rows:", len(comparison))

    print(
        "Average token_sort_ratio recall:",
        round(comparison["token_sort_mean_recall"].mean(), 2),
        "%",
    )

    print(
        "Average ratio recall:",
        round(comparison["ratio_mean_recall"].mean(), 2),
        "%",
    )

    print(
        "Average difference (token_sort - ratio):",
        round(comparison["recall_difference"].mean(), 2),
        "percentage points",
    )

    print("Token-sort wins:", int(comparison["token_sort_wins"].sum()))
    print("Ratio wins:", int(comparison["ratio_wins"].sum()))
    print("Ties:", int(comparison["tie"].sum()))

    print("\nSaved comparison to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
