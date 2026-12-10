
import ast

from src.ai_generator import AIGenerator
from src.code_evaluator import CodeEvaluator


STRATEGIES = {
    1: "Bubble",
    2: "Insertion",
    3: "Merge",
    4: "Quick",
    5: "Optimized Quick",
}


class StrategyGenerator:

    def __init__(self):
        self.ai = AIGenerator()
        self.evaluator = CodeEvaluator()

    def generate_strategy(self, data):
        size = len(data)

        if size <= 1:
            features = "Dataset has zero or one element."
        else:
            ascending = sum(
                data[i] <= data[i + 1]
                for i in range(size - 1)
            ) / (size - 1)

            descending = sum(
                data[i] >= data[i + 1]
                for i in range(size - 1)
            ) / (size - 1)

            unique_ratio = len(set(data)) / size

            features = f"""
Dataset size: {size}
Ascending ratio: {ascending:.3f}
Descending ratio: {descending:.3f}
Unique value ratio: {unique_ratio:.3f}
"""

        task = f"""
Choose the most suitable sorting algorithm for this dataset.

Available algorithms:
1 = Bubble
2 = Insertion
3 = Merge
4 = Quick
5 = Optimized Quick

Dataset information:
{features}

Return exactly one Python function:

def solve():
    return NUMBER

NUMBER must be an integer from 1 to 5.

Do not return anything else.
"""

        code = self.ai.generate_code(task)

        valid, message = self.evaluator.validate(code)

        if not valid:
            raise ValueError(f"AI strategy rejected: {message}")

        tree = ast.parse(code)
        function = tree.body[0]

        if len(function.body) != 1:
            raise ValueError("Strategy must contain exactly one return statement")

        statement = function.body[0]

        if not isinstance(statement, ast.Return):
            raise ValueError("Strategy must return a number")

        for number, name in STRATEGIES.items():
            accepted, _ = self.evaluator.evaluate(code, number)

            if accepted:
                print(f"AI selected: {name}")
                print(f"Successful model: {self.ai.last_model}")
                return name

        raise ValueError("AI returned an unsupported strategy")


if __name__ == "__main__":
    import random

    rng = random.Random(42)

    data = [
        rng.randint(0, 10000)
        for _ in range(500)
    ]

    generator = StrategyGenerator()
    selected = generator.generate_strategy(data)

    print("\nPROJECT ALPHA - AI STRATEGY")
    print("=" * 45)
    print(f"Dataset size: {len(data)}")
    print(f"Selected algorithm: {selected}")
