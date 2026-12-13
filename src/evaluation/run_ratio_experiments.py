
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from src.matching.baseline_matcher import run_baseline


RANDOM_SEEDS = [42, 123, 2025, 7, 99]

CORRUPTION_RATES = [0.10, 0.20, 0.30]

CONDITIONS = ["missing", "spelling", "combined"]

SIMILARITY_METHOD = "ratio"


def main():
    total_runs = (
        len(RANDOM_SEEDS)
        * len(CONDITIONS)
        * len(CORRUPTION_RATES)
    )

    current_run = 0

    for seed in RANDOM_SEEDS:
        for condition in CONDITIONS:
            for rate in CORRUPTION_RATES:
                current_run += 1

                print("\n" + "=" * 60)
                print(f"Alternative-method experiment {current_run}/{total_runs}")
                print(f"Condition: {condition}")
                print(f"Corruption rate: {rate:.0%}")
                print(f"Random seed: {seed}")
                print(f"Similarity method: {SIMILARITY_METHOD}")
                print("=" * 60)

                run_baseline(
                    condition=condition,
                    rate=rate,
                    seed=seed,
                    similarity_method=SIMILARITY_METHOD
                )

    print("\nAll alternative-method experiments completed.")
    print(f"Total runs: {total_runs}")


if __name__ == "__main__":
    main()
