
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from src.matching.baseline_matcher import run_baseline


def main():
    conditions = [
        "missing",
        "spelling",
        "strong_spelling",
        "combined"
    ]

    rates = [0.10, 0.20, 0.30]
    seeds = [42, 123, 2025, 7, 99]

    total_runs = len(conditions) * len(rates) * len(seeds)
    completed_runs = 0

    print("=" * 65)
    print("CORRUPTED DATASET BASELINE EXPERIMENTS")
    print("=" * 65)
    print("Conditions:", conditions)
    print("Rates:", rates)
    print("Seeds:", seeds)
    print("Total runs:", total_runs)

    for condition in conditions:
        for rate in rates:
            for seed in seeds:
                completed_runs += 1

                print("\n" + "=" * 65)
                print(
                    f"RUN {completed_runs}/{total_runs}: "
                    f"{condition.upper()} | "
                    f"{int(rate * 100)}% | SEED {seed}"
                )
                print("=" * 65)

                run_baseline(
                    condition=condition,
                    rate=rate,
                    seed=seed,
                    similarity_method="token_sort_ratio",
                    matching_fields=("name", "description")
                )

    print("\n" + "=" * 65)
    print("ALL CORRUPTED BASELINE EXPERIMENTS COMPLETED")
    print("Total runs:", completed_runs)
    print("=" * 65)


if __name__ == "__main__":
    main()
