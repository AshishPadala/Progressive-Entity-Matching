
from pathlib import Path
import sys

# Add the project root to the Python import path.
PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from src.matching.baseline_matcher import run_baseline


RANDOM_SEEDS = [42, 123, 2025, 7, 99]
CORRUPTION_RATES = [0.10, 0.20, 0.30]
CONDITIONS = ["missing", "spelling", "combined"]


def main():
    total_experiments = (
        len(RANDOM_SEEDS)
        * len(CORRUPTION_RATES)
        * len(CONDITIONS)
    )

    completed = 0

    print("=" * 65)
    print("MULTI-SEED PROGRESSIVE ENTITY MATCHING EXPERIMENTS")
    print("=" * 65)
    print("Seeds:", RANDOM_SEEDS)
    print("Conditions:", CONDITIONS)
    print("Rates:", CORRUPTION_RATES)
    print("Total experiments:", total_experiments)

    for seed in RANDOM_SEEDS:
        for condition in CONDITIONS:
            for rate in CORRUPTION_RATES:
                completed += 1

                print("\n" + "-" * 65)
                print(
                    f"Experiment {completed}/{total_experiments}: "
                    f"{condition}, {int(rate * 100)}%, seed {seed}"
                )
                print("-" * 65)

                run_baseline(
                    condition=condition,
                    rate=rate,
                    seed=seed
                )

    print("\n" + "=" * 65)
    print("ALL MULTI-SEED MATCHING EXPERIMENTS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
