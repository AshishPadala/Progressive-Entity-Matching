
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_DIR = Path.cwd()
RESULTS_DIR = PROJECT_DIR / "results" / "tables"
PROFILE_DIR = RESULTS_DIR / "profiling"

PROFILE_DIR.mkdir(parents=True, exist_ok=True)


WORKER_CODE = r"""
import json
import resource
import sys
import time
from pathlib import Path

PROJECT_DIR = Path.cwd()
sys.path.insert(0, str(PROJECT_DIR))

method = sys.argv[1]

start = time.perf_counter()

if method == "exhaustive":
    from src.matching.baseline_matcher import (
        load_datasets,
        calculate_similarity,
        RESULTS_DIR,
    )
    import pandas as pd

    abt, buy, ground_truth = load_datasets()

    results = []

    for _, abt_row in abt.iterrows():
        for _, buy_row in buy.iterrows():
            score = calculate_similarity(
                abt_row,
                buy_row,
                similarity_method="token_sort_ratio",
            )

            results.append({
                "idAbt": abt_row["id"],
                "idBuy": buy_row["id"],
                "similarity": score,
            })

    predictions = pd.DataFrame(results)

    predictions = predictions.sort_values(
        by="similarity",
        ascending=False,
    ).reset_index(drop=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / "baseline_ranked_pairs.csv"
    predictions.to_csv(output_file, index=False)

    pair_count = len(predictions)

elif method == "blocking":
    from src.matching.blocking_matcher import (
        load_datasets,
        generate_candidates,
        calculate_similarity,
        RESULTS_DIR,
    )
    import pandas as pd

    abt, buy, ground_truth = load_datasets()

    candidates = generate_candidates(abt, buy)

    abt_lookup = abt.set_index("id").to_dict("index")
    buy_lookup = buy.set_index("id").to_dict("index")

    results = []

    for id_abt, id_buy in candidates:
        score = calculate_similarity(
            abt_lookup[id_abt],
            buy_lookup[id_buy],
        )

        results.append({
            "idAbt": id_abt,
            "idBuy": id_buy,
            "similarity": score,
        })

    predictions = pd.DataFrame(results)

    predictions = predictions.sort_values(
        "similarity",
        ascending=False,
    ).reset_index(drop=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / "blocking_ranked_pairs.csv"
    predictions.to_csv(output_file, index=False)

    pair_count = len(predictions)

else:
    raise ValueError("Unknown profiling method: " + method)

elapsed_seconds = time.perf_counter() - start

# macOS reports ru_maxrss in bytes.
# Convert to megabytes.
peak_memory_mb = resource.getrusage(
    resource.RUSAGE_SELF
).ru_maxrss / (1024 * 1024)

result = {
    "method": method,
    "execution_time_seconds": elapsed_seconds,
    "peak_memory_mb": peak_memory_mb,
    "candidate_pairs": pair_count,
}

print("PROFILE_RESULT=" + json.dumps(result))
"""


def run_worker(method):
    print(f"\nRunning {method} matching...")
    print("-" * 60)

    start = time.perf_counter()

    process = subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER_CODE,
            method,
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
    )

    total_wall_time = time.perf_counter() - start

    if process.returncode != 0:
        print(process.stdout)
        print(process.stderr)
        raise RuntimeError(f"{method} profiling failed.")

    print(process.stdout)

    result_lines = [
        line for line in process.stdout.splitlines()
        if line.startswith("PROFILE_RESULT=")
    ]

    if not result_lines:
        raise RuntimeError(
            f"No profiling result returned for {method}."
        )

    result = json.loads(
        result_lines[-1].replace("PROFILE_RESULT=", "")
    )

    result["wall_time_seconds"] = total_wall_time

    return result


def main():
    print("MATCHING RUNTIME AND MEMORY EVALUATION")
    print("=" * 60)
    print("Dataset: Original Abt-Buy")
    print("Similarity method: token_sort_ratio")
    print("Measurement: Separate process per matching method")

    exhaustive = run_worker("exhaustive")
    blocking = run_worker("blocking")

    total_possible = exhaustive["candidate_pairs"]

    reduction_percent = (
        1 - blocking["candidate_pairs"] / total_possible
    ) * 100

    time_difference = (
        exhaustive["execution_time_seconds"]
        - blocking["execution_time_seconds"]
    )

    memory_difference = (
        exhaustive["peak_memory_mb"]
        - blocking["peak_memory_mb"]
    )

    summary = pd.DataFrame([
        {
            "method": exhaustive["method"],
            "execution_time_seconds":
                exhaustive["execution_time_seconds"],
            "peak_memory_mb": exhaustive["peak_memory_mb"],
            "candidate_pairs": exhaustive["candidate_pairs"],
        },
        {
            "method": blocking["method"],
            "execution_time_seconds":
                blocking["execution_time_seconds"],
            "peak_memory_mb": blocking["peak_memory_mb"],
            "candidate_pairs": blocking["candidate_pairs"],
        },
    ])

    summary["candidate_reduction_percent"] = [
        0.0,
        reduction_percent,
    ]

    output_file = PROFILE_DIR / "matching_runtime_memory_comparison.csv"
    summary.to_csv(output_file, index=False)

    print("\nFINAL COMPARISON")
    print("=" * 60)
    print(summary.round(3).to_string(index=False))

    print("\nADDITIONAL RESULTS")
    print("-" * 60)
    print(f"Candidate-pair reduction: {reduction_percent:.2f}%")
    print(f"Execution-time difference: {time_difference:.2f} seconds")
    print(f"Peak-memory difference: {memory_difference:.2f} MB")

    print("\nSaved results to:")
    print(output_file)


if __name__ == "__main__":
    import pandas as pd
    main()
