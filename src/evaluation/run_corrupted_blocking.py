
from pathlib import Path
import pandas as pd

from src.matching.blocking_matcher import run_blocking, RESULTS_DIR

CONDITIONS = [
    "missing",
    "spelling",
    "strong_spelling",
    "combined"
]

RATES = [0.10, 0.20, 0.30]

SEEDS = [42, 123, 2025, 7, 99]


def main():
    all_results = []

    total_experiments = (
        len(CONDITIONS) * len(RATES) * len(SEEDS)
    )

    experiment_number = 0

    print("CORRUPTED-DATA BLOCKING EXPERIMENTS")
    print("----------------------------------")
    print("Total experiments:", total_experiments)

    for condition in CONDITIONS:
        for rate in RATES:
            for seed in SEEDS:

                experiment_number += 1

                print("\n" + "=" * 65)
                print(
                    f"Experiment {experiment_number}/{total_experiments}"
                )
                print(
                    f"Condition: {condition} | "
                    f"Rate: {int(rate * 100)}% | Seed: {seed}"
                )
                print("=" * 65)

                result = run_blocking(
                    condition=condition,
                    rate=rate,
                    seed=seed
                )

                all_results.append(result)

    results_df = pd.DataFrame(all_results)

    raw_file = (
        RESULTS_DIR / "corrupted_blocking_results_raw.csv"
    )

    results_df.to_csv(raw_file, index=False)

    summary = (
        results_df
        .groupby(["condition", "rate"])
        .agg({
            "candidate_pairs": ["mean", "std"],
            "candidate_reduction_percent": ["mean", "std"],
            "retained_matches": ["mean", "std"],
            "excluded_matches": ["mean", "std"],
            "candidate_recall": ["mean", "std"]
        })
        .reset_index()
    )

    summary.columns = [
        "_".join(str(part) for part in column if part)
        for column in summary.columns
    ]

    summary["rate"] = summary["rate"] * 100

    summary_file = (
        RESULTS_DIR / "corrupted_blocking_results_summary.csv"
    )

    summary.to_csv(summary_file, index=False)

    print("\nALL EXPERIMENTS COMPLETED")
    print("-------------------------")
    print("Experiments completed:", len(results_df))

    print("\nSUMMARY")
    print("-------")
    print(summary.to_string(index=False))

    print("\nResults saved:")
    print(raw_file)
    print(summary_file)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    main()
