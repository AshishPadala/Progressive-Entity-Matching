
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    # 1. Generate corrupted datasets
    "src/corruption/introduce_noise.py",

    # 2. Original exhaustive matching experiments
    "src/matching/baseline_matcher.py",
    "src/evaluation/run_corrupted_baselines.py",
    "src/evaluation/progressive_recall.py",
    "src/evaluation/evaluate_missing_values.py",
    "src/evaluation/evaluate_spelling_noise.py",
    "src/evaluation/evaluate_combined_corruption.py",
    "src/evaluation/compare_data_quality.py",

    # 3. Multiple-seed experiments
    "src/evaluation/run_multiseed_experiments.py",
    "src/evaluation/evaluate_multiseed_recall.py",

    # 4. Alternative similarity method: ratio
    "src/evaluation/run_ratio_experiments.py",
    "src/evaluation/evaluate_ratio_recall.py",
    "src/evaluation/compare_similarity_methods.py",

    # 5. Blocking and preprocessing experiments
    "src/matching/blocking_matcher.py",
    "src/data_cleaning/preprocessing_experiment.py",

    # 6. Generate figures
    "src/evaluation/plot_progressive_recall.py",
    "src/evaluation/plot_missing_values.py",
    "src/evaluation/plot_data_quality_comparison.py",
    "src/evaluation/plot_blocking_comparison.py",
    "src/evaluation/plot_preprocessing_comparison.py",

    # 7. Runtime and memory profiling
    "src/evaluation/profile_matching_methods.py",
]


def main():
    total = len(SCRIPTS)

    for index, script in enumerate(SCRIPTS, start=1):
        print(
            f"\n{'=' * 60}\n"
            f"EXPERIMENT {index}/{total}: {script}\n"
            f"{'=' * 60}",
            flush=True,
        )

        script_path = PROJECT_DIR / script

        if not script_path.exists():
            raise SystemExit(f"MISSING SCRIPT: {script}")

        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=PROJECT_DIR,
        )

        if result.returncode != 0:
            raise SystemExit(f"FAILED: {script}")

    print(
        "\nALL EXPERIMENTS COMPLETED SUCCESSFULLY!",
        flush=True,
    )


if __name__ == "__main__":
    main()
