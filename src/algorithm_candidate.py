
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from typing import Optional


# --------------------------------------------------
# SEARCH SPACE
# --------------------------------------------------

PIVOT_STRATEGIES = (
    "first",
    "last",
    "middle",
    "median_of_three",
    "random",
)

PARTITION_STRATEGIES = (
    "two_way",
    "three_way",
)

INSERTION_THRESHOLDS = (
    0,
    8,
    16,
    24,
    32,
)

RECURSION_STRATEGIES = (
    "smaller_side_first",
    "explicit_stack",
)


# --------------------------------------------------
# ALGORITHM CONFIGURATION
# --------------------------------------------------

@dataclass(frozen=True)
class AlgorithmConfig:

    pivot_strategy: str = "median_of_three"

    partition_strategy: str = "three_way"

    insertion_threshold: int = 16

    recursion_strategy: str = "smaller_side_first"

    def __post_init__(self):

        if self.pivot_strategy not in PIVOT_STRATEGIES:
            raise ValueError(
                f"Invalid pivot strategy: {self.pivot_strategy}"
            )

        if self.partition_strategy not in PARTITION_STRATEGIES:
            raise ValueError(
                f"Invalid partition strategy: "
                f"{self.partition_strategy}"
            )

        if (
            type(self.insertion_threshold) is not int
            or self.insertion_threshold not in INSERTION_THRESHOLDS
        ):
            raise ValueError(
                f"Invalid insertion threshold: "
                f"{self.insertion_threshold}"
            )

        if self.recursion_strategy not in RECURSION_STRATEGIES:
            raise ValueError(
                f"Invalid recursion strategy: "
                f"{self.recursion_strategy}"
            )

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):

        if not isinstance(data, dict):
            raise TypeError(
                "Configuration must be a dictionary."
            )

        expected_fields = {
            "pivot_strategy",
            "partition_strategy",
            "insertion_threshold",
            "recursion_strategy",
        }

        if set(data) != expected_fields:
            raise ValueError(
                "Configuration contains missing or unknown fields."
            )

        return cls(**data)

    @property
    def fingerprint(self):

        serialized = json.dumps(
            self.to_dict(),
            sort_keys=True
        )

        return sha256(
            serialized.encode("utf-8")
        ).hexdigest()[:12]


# --------------------------------------------------
# ALGORITHM CANDIDATE
# --------------------------------------------------

@dataclass
class AlgorithmCandidate:

    config: AlgorithmConfig

    generation: int = 0

    fitness: Optional[float] = None

    median_time: Optional[float] = None

    correct: bool = False

    evaluated: bool = False

    error: Optional[str] = None

    def __post_init__(self):

        if not isinstance(self.config, AlgorithmConfig):
            raise TypeError(
                "Candidate requires an AlgorithmConfig."
            )

        if self.generation < 0:
            raise ValueError(
                "Generation cannot be negative."
            )

    @property
    def candidate_id(self):
        return self.config.fingerprint

    def describe(self):

        return {
            "candidate_id": self.candidate_id,
            "generation": self.generation,
            "config": self.config.to_dict(),
            "fitness": self.fitness,
            "median_time": self.median_time,
            "correct": self.correct,
            "evaluated": self.evaluated,
            "error": self.error,
        }


# --------------------------------------------------
# EXHAUSTIVE SEARCH SPACE GENERATOR
# --------------------------------------------------

def generate_all_configs():

    configurations = []

    combinations = product(
        PIVOT_STRATEGIES,
        PARTITION_STRATEGIES,
        INSERTION_THRESHOLDS,
        RECURSION_STRATEGIES,
    )

    for (
        pivot,
        partition,
        threshold,
        recursion
    ) in combinations:

        config = AlgorithmConfig(
            pivot_strategy=pivot,
            partition_strategy=partition,
            insertion_threshold=threshold,
            recursion_strategy=recursion,
        )

        configurations.append(config)

    return configurations


def generate_candidates(generation=0):

    if generation < 0:
        raise ValueError(
            "Generation cannot be negative."
        )

    return [
        AlgorithmCandidate(
            config=config,
            generation=generation
        )
        for config in generate_all_configs()
    ]


# --------------------------------------------------
# MODULE TEST
# --------------------------------------------------

if __name__ == "__main__":

    configs = generate_all_configs()

    candidates = generate_candidates(generation=0)

    print("\nPROJECT ALPHA - ALGORITHM CANDIDATE SYSTEM")
    print("=" * 65)

    print(f"Pivot strategies: {len(PIVOT_STRATEGIES)}")
    print(f"Partition strategies: {len(PARTITION_STRATEGIES)}")
    print(f"Insertion thresholds: {len(INSERTION_THRESHOLDS)}")
    print(f"Recursion strategies: {len(RECURSION_STRATEGIES)}")

    print(f"\nTotal configurations: {len(configs)}")
    print(f"Total candidates: {len(candidates)}")

    unique_ids = {
        candidate.candidate_id
        for candidate in candidates
    }

    print(f"Unique candidate IDs: {len(unique_ids)}")

    print("\nFIRST FIVE CANDIDATES")
    print("-" * 65)

    for candidate in candidates[:5]:

        print(candidate.describe())

    print("\nCONFIGURATION TESTS")

    assert len(configs) == 100
    assert len(unique_ids) == 100

    assert all(
        isinstance(candidate, AlgorithmCandidate)
        for candidate in candidates
    )

    # Configuration serialization test.
    original = configs[0]

    restored = AlgorithmConfig.from_dict(
        original.to_dict()
    )

    assert original == restored
    assert original.fingerprint == restored.fingerprint

    print("All configuration checks passed.")

    print("\nCANDIDATE SYSTEM READY")
