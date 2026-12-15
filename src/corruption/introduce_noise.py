
import pandas as pd
import numpy as np
from pathlib import Path
import string

# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "corrupted"

# Experimental settings
RANDOM_SEEDS = [42, 123, 2025, 7, 99]
CORRUPTION_RATES = [0.10, 0.20, 0.30]

# Strong spelling-noise settings
MIN_STRONG_EDITS = 2
MAX_STRONG_EDITS = 3


def load_datasets():
    abt = pd.read_csv(DATA_DIR / "Abt.csv", encoding="cp1252")
    buy = pd.read_csv(DATA_DIR / "Buy.csv", encoding="cp1252")
    return abt, buy


def introduce_missing_values(df, rate, seed):
    """Add artificial missing values to name and description."""
    corrupted = df.copy()
    rng = np.random.default_rng(seed)

    for column in ["name", "description"]:
        eligible_indices = corrupted.index[corrupted[column].notna()]
        number_to_remove = int(len(eligible_indices) * rate)

        selected_indices = rng.choice(
            eligible_indices,
            size=number_to_remove,
            replace=False
        )

        corrupted.loc[selected_indices, column] = np.nan

    return corrupted


def introduce_spelling_noise(df, rate, seed):
    """Transpose one adjacent pair of different characters."""
    corrupted = df.copy()
    rng = np.random.default_rng(seed)

    eligible_indices = corrupted.index[corrupted["name"].notna()]
    number_to_change = int(len(eligible_indices) * rate)

    selected_indices = rng.choice(
        eligible_indices,
        size=number_to_change,
        replace=False
    )

    for index in selected_indices:
        value = str(corrupted.at[index, "name"])
        characters = list(value)

        possible_positions = [
            i for i in range(len(characters) - 1)
            if characters[i] != characters[i + 1]
        ]

        if possible_positions:
            position = rng.choice(possible_positions)
            characters[position], characters[position + 1] = (
                characters[position + 1],
                characters[position]
            )
            corrupted.at[index, "name"] = "".join(characters)

    return corrupted


def introduce_strong_spelling_noise(df, rate, seed):
    """
    Apply multiple character-level errors to selected product names.

    Each selected name receives 2-3 randomly chosen edits:
    substitution, deletion, insertion, or transposition.
    """
    corrupted = df.copy()
    rng = np.random.default_rng(seed)

    eligible_indices = corrupted.index[corrupted["name"].notna()]
    number_to_change = int(len(eligible_indices) * rate)

    selected_indices = rng.choice(
        eligible_indices,
        size=number_to_change,
        replace=False
    )

    alphabet = string.ascii_lowercase + string.digits

    for index in selected_indices:
        value = str(corrupted.at[index, "name"])

        if len(value.strip()) < 3:
            continue

        characters = list(value.lower())

        number_of_edits = int(
            rng.integers(MIN_STRONG_EDITS, MAX_STRONG_EDITS + 1)
        )

        for _ in range(number_of_edits):
            operation = rng.choice([
                "substitution",
                "deletion",
                "insertion",
                "transposition"
            ])

            if operation == "substitution" and characters:
                position = int(rng.integers(0, len(characters)))
                replacement = rng.choice(list(alphabet))
                characters[position] = replacement

            elif operation == "deletion" and len(characters) > 3:
                position = int(rng.integers(0, len(characters)))
                del characters[position]

            elif operation == "insertion":
                position = int(rng.integers(0, len(characters) + 1))
                inserted = rng.choice(list(alphabet))
                characters.insert(position, inserted)

            elif operation == "transposition" and len(characters) > 1:
                position = int(rng.integers(0, len(characters) - 1))
                characters[position], characters[position + 1] = (
                    characters[position + 1],
                    characters[position]
                )

        corrupted.at[index, "name"] = "".join(characters)

    return corrupted


def introduce_combined_corruption(df, missing_rate, spelling_rate, seed):
    """Apply missing-value corruption followed by original spelling noise."""
    corrupted = introduce_missing_values(
        df, missing_rate, seed
    )

    corrupted = introduce_spelling_noise(
        corrupted, spelling_rate, seed + 1
    )

    return corrupted


def save_dataset(df, dataset_name, condition, percentage, seed):
    filename = (
        f"{dataset_name}_{condition}_{percentage}_seed{seed}.csv"
    )

    output_path = OUTPUT_DIR / filename
    df.to_csv(output_path, index=False)


def main():
    abt, buy = load_datasets()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_saved = 0

    for seed in RANDOM_SEEDS:
        print(f"\n========== RANDOM SEED {seed} ==========")

        for rate in CORRUPTION_RATES:
            percentage = int(rate * 100)

            # Original missing-value corruption
            abt_missing = introduce_missing_values(abt, rate, seed)
            buy_missing = introduce_missing_values(buy, rate, seed)

            # Original spelling-noise corruption
            abt_spelling = introduce_spelling_noise(abt, rate, seed)
            buy_spelling = introduce_spelling_noise(buy, rate, seed)

            # Strong spelling-noise corruption
            abt_strong = introduce_strong_spelling_noise(
                abt, rate, seed
            )
            buy_strong = introduce_strong_spelling_noise(
                buy, rate, seed
            )

            # Original combined corruption
            abt_combined = introduce_combined_corruption(
                abt, rate, rate, seed
            )
            buy_combined = introduce_combined_corruption(
                buy, rate, rate, seed
            )

            datasets = {
                "missing": (abt_missing, buy_missing),
                "spelling": (abt_spelling, buy_spelling),
                "strong_spelling": (abt_strong, buy_strong),
                "combined": (abt_combined, buy_combined)
            }

            for condition, (abt_result, buy_result) in datasets.items():
                save_dataset(
                    abt_result, "Abt", condition, percentage, seed
                )
                save_dataset(
                    buy_result, "Buy", condition, percentage, seed
                )
                total_saved += 2

            print(
                f"{percentage}% corruption datasets generated "
                f"for seed {seed}."
            )

    print("\nAll multi-seed corruption datasets generated.")
    print("Random seeds:", RANDOM_SEEDS)
    print("Corruption rates:", CORRUPTION_RATES)
    print("Total new files saved:", total_saved)


if __name__ == "__main__":
    main()
