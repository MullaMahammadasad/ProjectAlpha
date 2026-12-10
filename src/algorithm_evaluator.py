
import multiprocessing
import random
import statistics
import time

from dataclasses import dataclass, asdict
from typing import Optional

from src.algorithm_candidate import (
    AlgorithmCandidate,
    AlgorithmConfig,
)


# --------------------------------------------------
# ORIGINAL TRUSTED ALGORITHMS
# --------------------------------------------------

def _get_algorithms():

    from src.sorting_algorithms import (
        bubble_sort,
        insertion_sort,
        merge_sort,
        quick_sort,
        quick_sort_optimized,
    )

    return {
        "Bubble": bubble_sort,
        "Insertion": insertion_sort,
        "Merge": merge_sort,
        "Quick": quick_sort,
        "Optimized Quick": quick_sort_optimized,

        # Standard library baseline
        "Python sorted": sorted,
    }

# --------------------------------------------------
# EVALUATION RESULT
# --------------------------------------------------

@dataclass
class EvaluationResult:

    algorithm: str

    passed: bool = False
    input_preserved: bool = False
    timed_out: bool = False

    median_time_seconds: Optional[float] = None
    mean_time_seconds: Optional[float] = None
    stdev_time_seconds: Optional[float] = None

    timings_seconds: Optional[list] = None

    error: Optional[str] = None

    candidate_id: Optional[str] = None

    fitness: Optional[float] = None

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------
# WORKER PROCESS
# --------------------------------------------------

def _evaluation_worker(
    connection,
    algorithm_name,
    candidate_config,
    data,
    repeats,
):
    try:

        # ------------------------------------------
        # LOAD TRUSTED ALGORITHM
        # ------------------------------------------

        if candidate_config is not None:

            # Reconstruct configuration inside worker.
            config = AlgorithmConfig.from_dict(
                candidate_config
            )

            from src.algorithm_factory import AlgorithmFactory

            algorithm = AlgorithmFactory().build(
                config
            )

        else:

            algorithms = _get_algorithms()

            algorithm = algorithms[algorithm_name]

        original = data.copy()
        expected = sorted(data)

        # ------------------------------------------
        # WARM-UP
        # ------------------------------------------

        warmup_data = data.copy()

        warmup_result = algorithm(warmup_data)

        if warmup_result != expected:

            raise ValueError(
                "Warm-up produced incorrect output."
            )

        if warmup_data != original:

            raise ValueError(
                "Algorithm modified the original input."
            )

        timings = []

        # ------------------------------------------
        # REPEATED EXECUTION
        # ------------------------------------------

        for _ in range(repeats):

            working_data = data.copy()

            start = time.perf_counter_ns()

            result = algorithm(working_data)

            elapsed = (
                time.perf_counter_ns() - start
            )

            elapsed_seconds = (
                elapsed / 1_000_000_000
            )

            # Correctness checking outside timer.
            if result != expected:

                raise ValueError(
                    "Algorithm returned incorrect output."
                )

            if working_data != original:

                raise ValueError(
                    "Algorithm modified its input."
                )

            timings.append(elapsed_seconds)

        # ------------------------------------------
        # STATISTICS
        # ------------------------------------------

        median_time = statistics.median(timings)

        mean_time = statistics.mean(timings)

        stdev_time = (
            statistics.stdev(timings)
            if len(timings) > 1
            else 0.0
        )

        result_data = {
            "passed": True,
            "input_preserved": True,
            "timed_out": False,
            "median_time_seconds": median_time,
            "mean_time_seconds": mean_time,
            "stdev_time_seconds": stdev_time,
            "timings_seconds": timings,
            "error": None,
        }

        connection.send(result_data)

    except Exception as error:

        connection.send({
            "passed": False,
            "input_preserved": False,
            "timed_out": False,
            "median_time_seconds": None,
            "mean_time_seconds": None,
            "stdev_time_seconds": None,
            "timings_seconds": [],
            "error": str(error),
        })

    finally:

        connection.close()


# --------------------------------------------------
# MAIN EVALUATOR
# --------------------------------------------------

class AlgorithmEvaluator:

    def __init__(
        self,
        timeout_seconds=5.0,
        repeats=7,
        max_input_size=20000,
    ):

        if timeout_seconds <= 0:
            raise ValueError(
                "Timeout must be positive."
            )

        if repeats < 1:
            raise ValueError(
                "Repeats must be at least 1."
            )

        if max_input_size < 1:
            raise ValueError(
                "Maximum input size must be positive."
            )

        self.timeout_seconds = timeout_seconds
        self.repeats = repeats
        self.max_input_size = max_input_size

        self.context = multiprocessing.get_context(
            "spawn"
        )

    # ----------------------------------------------
    # INPUT VALIDATION
    # ----------------------------------------------

    def _validate_input(self, data):

        if not isinstance(data, list):

            raise TypeError(
                "Input must be a Python list."
            )

        if len(data) > self.max_input_size:

            raise ValueError(
                "Input exceeds maximum permitted size."
            )

        if any(
            type(value) is not int
            for value in data
        ):

            raise TypeError(
                "Only integer elements are supported."
            )

    # ----------------------------------------------
    # EVALUATE ONE ALGORITHM OR CANDIDATE
    # ----------------------------------------------

    def evaluate(
        self,
        algorithm_name,
        data,
    ):

        self._validate_input(data)

        candidate_config = None
        candidate_id = None

        # ------------------------------------------
        # IDENTIFY CANDIDATE
        # ------------------------------------------

        if isinstance(
            algorithm_name,
            AlgorithmCandidate
        ):

            candidate = algorithm_name

            candidate_config = (
                candidate.config.to_dict()
            )

            candidate_id = candidate.candidate_id

            name = f"Candidate:{candidate_id}"

        elif isinstance(algorithm_name, str):

            algorithms = _get_algorithms()

            if algorithm_name not in algorithms:

                raise ValueError(
                    f"Unregistered algorithm: {algorithm_name}"
                )

            name = algorithm_name

        else:

            raise TypeError(
                "Expected an algorithm name or AlgorithmCandidate."
            )

        result = EvaluationResult(
            algorithm=name,
            candidate_id=candidate_id,
            timings_seconds=[],
        )

        # ------------------------------------------
        # CREATE WORKER PROCESS
        # ------------------------------------------

        parent_connection, child_connection = (
            self.context.Pipe(duplex=False)
        )

        process = self.context.Process(
            target=_evaluation_worker,
            args=(
                child_connection,
                name if candidate_config is None else None,
                candidate_config,
                data,
                self.repeats,
            )
        )

        started = False

        try:

            process.start()

            started = True

            child_connection.close()

            # --------------------------------------
            # WAIT WITH TIMEOUT
            # --------------------------------------

            if parent_connection.poll(
                self.timeout_seconds
            ):

                worker_result = parent_connection.recv()

                process.join(timeout=1.0)

                if process.is_alive():

                    process.terminate()
                    process.join()

                    result.error = (
                        "Worker did not terminate normally."
                    )

                    return result

                result = EvaluationResult(
                    algorithm=name,
                    candidate_id=candidate_id,
                    **worker_result,
                )

                # ----------------------------------
                # CALCULATE FITNESS
                # ----------------------------------

                if result.passed:

                    result.fitness = (
                        1.0 / result.median_time_seconds
                        if result.median_time_seconds > 0
                        else 0.0
                    )

                return result

            # --------------------------------------
            # TIMEOUT HANDLING
            # --------------------------------------

            if process.is_alive():

                process.terminate()
                process.join()

            result.timed_out = True

            result.error = (
                f"Execution exceeded "
                f"{self.timeout_seconds:.2f} seconds."
            )

            return result

        except (EOFError, OSError) as error:

            result.error = (
                f"Worker communication failed: {error}"
            )

            return result

        except Exception as error:

            result.error = (
                f"Evaluation process failed: {error}"
            )

            return result

        finally:

            parent_connection.close()
            child_connection.close()

            if started:

                if process.is_alive():

                    process.terminate()
                    process.join()

                process.close()

    # ----------------------------------------------
    # EVALUATE ONE CANDIDATE AND UPDATE ITS FITNESS
    # ----------------------------------------------

    def evaluate_candidate(
        self,
        candidate,
        data,
    ):

        if not isinstance(candidate, AlgorithmCandidate):

            raise TypeError(
                "Expected an AlgorithmCandidate."
            )

        result = self.evaluate(
            candidate,
            data
        )

        candidate.evaluated = True
        candidate.correct = result.passed

        candidate.median_time = (
            result.median_time_seconds
        )

        candidate.fitness = result.fitness

        candidate.error = result.error

        return result

    # ----------------------------------------------
    # EVALUATE ORIGINAL ALGORITHMS
    # ----------------------------------------------

    def evaluate_many(
        self,
        algorithm_names,
        data,
        seed=42,
    ):

        algorithms = _get_algorithms()

        if not algorithm_names:

            raise ValueError(
                "At least one algorithm is required."
            )

        if len(set(algorithm_names)) != len(algorithm_names):

            raise ValueError(
                "Duplicate algorithm names are not allowed."
            )

        for name in algorithm_names:

            if name not in algorithms:

                raise ValueError(
                    f"Unregistered algorithm: {name}"
                )

        rng = random.Random(seed)

        execution_order = list(algorithm_names)

        rng.shuffle(execution_order)

        results = {}

        for name in execution_order:

            results[name] = self.evaluate(
                name,
                data
            )

        return results

    # ----------------------------------------------
    # EVALUATE A POPULATION OF CANDIDATES
    # ----------------------------------------------

    def evaluate_candidates(
        self,
        candidates,
        data,
        seed=42,
    ):

        if not candidates:

            raise ValueError(
                "Candidate population cannot be empty."
            )

        candidate_ids = [
            candidate.candidate_id
            for candidate in candidates
        ]

        if len(set(candidate_ids)) != len(candidate_ids):

            raise ValueError(
                "Duplicate candidate configurations detected."
            )

        rng = random.Random(seed)

        execution_order = list(candidates)

        rng.shuffle(execution_order)

        results = {}

        for index, candidate in enumerate(
            execution_order,
            start=1
        ):

            if not isinstance(
                candidate,
                AlgorithmCandidate
            ):

                raise TypeError(
                    "Population contains an invalid candidate."
                )

            result = self.evaluate_candidate(
                candidate,
                data
            )

            results[candidate.candidate_id] = result

            print(
                f"Candidate {index:3}/{len(candidates)} | "
                f"ID: {candidate.candidate_id} | "
                f"Passed: {result.passed} | "
                f"Fitness: {result.fitness}"
            )

        return results


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

def print_results(results):

    print("\nPROJECT ALPHA - CANDIDATE EVALUATION")
    print("=" * 75)

    for name, result in results.items():

        print(f"\nAlgorithm: {name}")

        if result.passed:

            print("Status: ACCEPTED")

            print(
                f"Median time: "
                f"{result.median_time_seconds * 1000:.4f} ms"
            )

            print(
                f"Mean time: "
                f"{result.mean_time_seconds * 1000:.4f} ms"
            )

            print(
                f"Standard deviation: "
                f"{result.stdev_time_seconds * 1000:.4f} ms"
            )

            print(
                f"Fitness: {result.fitness:.4f}"
            )

            print(
                f"Input preserved: "
                f"{result.input_preserved}"
            )

        else:

            print("Status: REJECTED")

            print(f"Error: {result.error}")

            if result.timed_out:

                print("Reason: TIMEOUT")


# --------------------------------------------------
# MODULE TEST
# --------------------------------------------------

if __name__ == "__main__":

    evaluator = AlgorithmEvaluator(
        timeout_seconds=5.0,
        repeats=7,
        max_input_size=20000,
    )

    test_data = [
        9, 3, 7, 1, 8, 2, 6, 4, 5
    ]

    original_algorithms = [
        "Bubble",
        "Insertion",
        "Merge",
        "Quick",
        "Optimized Quick",
    ]

    results = evaluator.evaluate_many(
        original_algorithms,
        test_data,
    )

    print_results(results)

    print("\nEVALUATOR COMPLETED")
