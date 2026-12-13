
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from src.matching.baseline_matcher import run_baseline


def main():
    conditions = ["missing", "spelling", "combined"]
    rates = [0.10, 0.20, 0.30]

    for condition in conditions:
        for rate in rates:
            print("\n" + "=" * 55)
            print(f"RUNNING {condition.upper()} BASELINE AT {int(rate * 100)}%")
            print("=" * 55)

            run_baseline(condition, rate)


if __name__ == "__main__":
    main()
