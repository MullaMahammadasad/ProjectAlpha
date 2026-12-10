
import json
import random
import statistics
import time
from pathlib import Path

from src.algorithm_candidate import (
    AlgorithmCandidate,
    AlgorithmConfig,
)
from src.algorithm_evaluator import AlgorithmEvaluator


# ==================================================
# EXPERIMENT SETTINGS
# ==================================================

INPUT_FILE = Path("data/exhaustive_validation_v2.json")
OUTPUT_FILE = Path("data/finalist_validation.json")

DATASET_SIZE = 2000
REPLICATES = 5
EVALUATION_REPEATS = 7

# Different from the previous experiment's seed.
RANDOM_SEED = 20270101

BASELINES = [
    "Python sorted",
    "Merge",
    "Optimized Quick",
]

PATTERNS = [
    "random",
    "sorted",
    "reverse",
    "nearly_sorted",
    "duplicates",
]


# ==================================================
# LOAD TOP FIVE CANDIDATES
# ==================================================

def load_finalists():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Previous results not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        previous_results = json.load(file)

    if not isinstance(previous_results, dict):
        raise ValueError("Unexpected previous results format.")

    records = previous_results.get("candidates")

    if not isinstance(records, list):
        raise ValueError("Candidate list not found in JSON.")

    valid_records = []

    for record in records:

        if not isinstance(record, dict):
            continue

        if record.get("passed") is not True:
            continue

        config_data = record.get("config")

        score = record.get("overall_median_seconds")

        if not isinstance(config_data, dict):
            continue

        if score is None or float(score) <= 0:
            continue

        valid_records.append({
            "score": float(score),
            "config": config_data,
        })

    if len(valid_records) < 5:
        raise ValueError(
            "Fewer than five valid candidates were found."
        )

    # Lowest median execution time is best.
    valid_records.sort(
        key=lambda item: item["score"]
    )

    finalists = []
    seen = set()

    for record in valid_records:

        config = AlgorithmConfig.from_dict(
            record["config"]
        )

        candidate = AlgorithmCandidate(
            config=config
        )

        if candidate.candidate_id in seen:
            continue

        seen.add(candidate.candidate_id)
        finalists.append(candidate)

        if len(finalists) == 5:
            break

    if len(finalists) != 5:
        raise ValueError(
            "Could not load five unique finalists."
        )

    return finalists


# ==================================================
# GENERATE INDEPENDENT HOLDOUT DATASETS
# ==================================================

def generate_datasets():

    rng = random.Random(RANDOM_SEED)

    datasets = []

    for pattern in PATTERNS:

        for replicate in range(REPLICATES):

            if pattern == "random":

                data = [
                    rng.randint(0, DATASET_SIZE * 10)
                    for _ in range(DATASET_SIZE)
                ]

            elif pattern == "sorted":

                data = [
                    rng.randint(0, DATASET_SIZE * 10)
                    for _ in range(DATASET_SIZE)
                ]

                data.sort()

            elif pattern == "reverse":

                data = [
                    rng.randint(0, DATASET_SIZE * 10)
                    for _ in range(DATASET_SIZE)
                ]

                data.sort(reverse=True)

            elif pattern == "nearly_sorted":

                data = [
                    rng.randint(0, DATASET_SIZE * 10)
                    for _ in range(DATASET_SIZE)
                ]

                data.sort()

                swaps = max(1, DATASET_SIZE // 100)

                for _ in range(swaps):

                    first = rng.randrange(DATASET_SIZE)
                    second = rng.randrange(DATASET_SIZE)

                    data[first], data[second] = (
                        data[second],
                        data[first],
                    )

            elif pattern == "duplicates":

                data = [
                    rng.randint(0, 20)
                    for _ in range(DATASET_SIZE)
                ]

            datasets.append({
                "pattern": pattern,
                "replicate": replicate + 1,
                "data": data,
            })

    return datasets


# ==================================================
# MAIN EXPERIMENT
# ==================================================

def main():

    print("\nPROJECT ALPHA - FINALIST VALIDATION")
    print("=" * 70)

    # ----------------------------------------------
    # LOAD FINALISTS
    # ----------------------------------------------

    print("\nLoading top five candidates...")

    finalists = load_finalists()

    for index, candidate in enumerate(finalists, start=1):

        print(
            f"{index}. {candidate.candidate_id} | "
            f"{candidate.config.to_dict()}"
        )

    # ----------------------------------------------
    # CREATE HOLDOUT DATA
    # ----------------------------------------------

    datasets = generate_datasets()

    print("\nHOLDOUT DATASETS")
    print("-" * 70)
    print(f"Dataset size: {DATASET_SIZE}")
    print(f"Patterns: {len(PATTERNS)}")
    print(f"Replicates per pattern: {REPLICATES}")
    print(f"Total datasets: {len(datasets)}")
    print(f"Random seed: {RANDOM_SEED}")

    # ----------------------------------------------
    # INITIALIZE EVALUATOR
    # ----------------------------------------------

    evaluator = AlgorithmEvaluator(
        timeout_seconds=15,
        repeats=EVALUATION_REPEATS,
        max_input_size=20000,
    )

    # ----------------------------------------------
    # PREPARE RESULT STORAGE
    # ----------------------------------------------

    results = {}

    for candidate in finalists:

        results[candidate.candidate_id] = {
            "type": "candidate",
            "config": candidate.config.to_dict(),
            "measurements": {},
        }

    for baseline in BASELINES:

        results[baseline] = {
            "type": "baseline",
            "measurements": {},
        }

    total_evaluations = (
        len(finalists) + len(BASELINES)
    ) * len(datasets)

    completed = 0

    experiment_start = time.perf_counter()

    # ----------------------------------------------
    # RUN EXPERIMENT
    # ----------------------------------------------

    print("\nSTARTING EVALUATIONS")
    print("-" * 70)

    for dataset_index, dataset in enumerate(datasets):

        pattern = dataset["pattern"]
        replicate = dataset["replicate"]
        data = dataset["data"]

        # Randomize execution order for each dataset.
        methods = [
            ("candidate", candidate)
            for candidate in finalists
        ]

        methods.extend([
            ("baseline", baseline)
            for baseline in BASELINES
        ])

        rng = random.Random(
            RANDOM_SEED + dataset_index
        )

        rng.shuffle(methods)

        print(
            f"\nDataset: {pattern} | "
            f"Replicate: {replicate}/{REPLICATES}"
        )

        for method_type, method in methods:

            if method_type == "candidate":

                candidate = method
                name = candidate.candidate_id

                evaluation = evaluator.evaluate_candidate(
                    candidate,
                    data,
                )

            else:

                name = method

                evaluation = evaluator.evaluate(
                    name,
                    data,
                )

            completed += 1

            if not evaluation.passed:

                raise RuntimeError(
                    f"Evaluation failed!\n"
                    f"Method: {name}\n"
                    f"Pattern: {pattern}\n"
                    f"Replicate: {replicate}\n"
                    f"Error: {evaluation.error}"
                )

            if evaluation.median_time_seconds is None:
                raise RuntimeError(
                    f"Missing timing result for {name}."
                )

            elapsed_ms = (
                evaluation.median_time_seconds * 1000
            )

            measurements = results[name]["measurements"]

            if pattern not in measurements:
                measurements[pattern] = []

            measurements[pattern].append(elapsed_ms)

            print(
                f"{completed:3}/{total_evaluations} | "
                f"{name:20} | "
                f"{elapsed_ms:.4f} ms"
            )

    elapsed = time.perf_counter() - experiment_start

    # ==================================================
    # ANALYZE RESULTS
    # ==================================================

    print("\n\nANALYZING RESULTS")
    print("=" * 70)

    summary = {}

    for name, record in results.items():

        pattern_medians = {}

        all_values = []

        for pattern, values in record["measurements"].items():

            pattern_medians[pattern] = statistics.median(
                values
            )

            all_values.extend(values)

        summary[name] = {
            "type": record["type"],
            "config": record.get("config"),
            "pattern_medians_ms": pattern_medians,
            "overall_median_ms": statistics.median(
                all_values
            ),
            "raw_measurements_ms": record["measurements"],
        }

    # ==================================================
    # SPEEDUP AGAINST PYTHON SORTED
    # ==================================================

    sorted_results = summary["Python sorted"]

    for name, record in summary.items():

        speedups = {}

        for pattern in PATTERNS:

            method_time = record[
                "pattern_medians_ms"
            ][pattern]

            sorted_time = sorted_results[
                "pattern_medians_ms"
            ][pattern]

            speedups[pattern] = (
                sorted_time / method_time
            )

        record["speedup_vs_python_sorted"] = speedups

    # ==================================================
    # PATTERN WIN COUNTS
    # ==================================================

    pattern_wins = {
        name: 0
        for name in summary
    }

    pattern_winners = {}

    for pattern in PATTERNS:

        winner = min(
            summary,
            key=lambda name: summary[name][
                "pattern_medians_ms"
            ][pattern],
        )

        pattern_winners[pattern] = winner
        pattern_wins[winner] += 1

    # ==================================================
    # RANKING
    # ==================================================

    ranking = sorted(
        summary.items(),
        key=lambda item: item[1]["overall_median_ms"],
    )

    # ==================================================
    # DISPLAY RESULTS
    # ==================================================

    print("\nFINAL RESULTS")
    print("=" * 80)

    for rank, (name, record) in enumerate(
        ranking,
        start=1,
    ):

        print(f"\n{rank}. {name}")

        print(
            f"Overall median: "
            f"{record['overall_median_ms']:.4f} ms"
        )

        print(
            f"Pattern wins: {pattern_wins[name]}/5"
        )

        for pattern in PATTERNS:

            timing = record[
                "pattern_medians_ms"
            ][pattern]

            speedup = record[
                "speedup_vs_python_sorted"
            ][pattern]

            print(
                f"  {pattern:15} "
                f"{timing:10.4f} ms | "
                f"vs sorted: {speedup:.3f}x"
            )

    # ==================================================
    # DISPLAY PATTERN WINNERS
    # ==================================================

    print("\nPATTERN WINNERS")
    print("-" * 70)

    for pattern, winner in pattern_winners.items():

        print(
            f"{pattern:20} -> {winner}"
        )

    # ==================================================
    # SAVE RESULTS
    # ==================================================

    output = {
        "experiment": "Project Alpha Finalist Validation",
        "random_seed": RANDOM_SEED,
        "dataset_size": DATASET_SIZE,
        "replicates": REPLICATES,
        "evaluation_repeats": EVALUATION_REPEATS,
        "patterns": PATTERNS,
        "elapsed_seconds": elapsed,
        "total_evaluations": completed,
        "results": summary,
        "pattern_wins": pattern_wins,
        "pattern_winners": pattern_winners,
        "ranking": [
            {
                "rank": rank,
                "name": name,
                "overall_median_ms": record[
                    "overall_median_ms"
                ],
                "pattern_wins": pattern_wins[name],
            }
            for rank, (name, record) in enumerate(
                ranking,
                start=1,
            )
        ],
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
        )

    # ==================================================
    # COMPLETION
    # ==================================================

    print("\n" + "=" * 70)
    print("FINALIST VALIDATION COMPLETED")
    print("=" * 70)

    print(f"Evaluations: {completed}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Results saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
