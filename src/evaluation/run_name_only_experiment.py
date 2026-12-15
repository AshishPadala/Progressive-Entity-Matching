
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from src.matching.baseline_matcher import run_baseline


def main():
    print("=" * 60)
    print("NAME-ONLY ENTITY MATCHING EXPERIMENT")
    print("=" * 60)

    run_baseline(
        condition="original",
        similarity_method="token_sort_ratio",
        matching_fields=("name",)
    )

    print("\nName-only experiment completed.")


if __name__ == "__main__":
    main()
