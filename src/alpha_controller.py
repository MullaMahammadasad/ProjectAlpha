
import json
from pathlib import Path

from src.ai_generator import AIGenerator
from src.code_evaluator import CodeEvaluator


class AlphaController:
    def __init__(self):
        self.ai = AIGenerator()
        self.evaluator = CodeEvaluator()
        self.history = []
        self.best_code = None

    def run(self, task, expected, attempts=3):
        successful = 0

        for attempt in range(1, attempts + 1):
            print(f"\nAttempt {attempt}/{attempts}")

            try:
                code = self.ai.generate_code(task)
                passed, message = self.evaluator.evaluate(
                    code, expected
                )

                record = {
                    "attempt": attempt,
                    "model": self.ai.last_model,
                    "code": code,
                    "passed": passed,
                    "message": message,
                }

                self.history.append(record)

                print("Model:", self.ai.last_model)
                print("Code:", code)
                print("Evaluation:", message)

                if passed:
                    successful += 1
                    self.best_code = code
                    print("Candidate accepted!")
                else:
                    print("Candidate rejected.")

            except Exception as error:
                print("Attempt failed:", error)

                self.history.append({
                    "attempt": attempt,
                    "passed": False,
                    "message": str(error),
                })

        self.save_results()

        print("\n========== FINAL RESULTS ==========")
        print("Attempts:", attempts)
        print("Successful:", successful)

        if self.best_code:
            print("\nBest accepted candidate:")
            print(self.best_code)
        else:
            print("\nNo valid candidate found.")

        return self.best_code

    def save_results(self):
        output = Path("data/alpha_results.json")
        output.parent.mkdir(exist_ok=True)

        output.write_text(
            json.dumps(self.history, indent=4),
            encoding="utf-8"
        )

        print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    controller = AlphaController()

    controller.run(
        task="Write solve() that returns 10 multiplied by 5.",
        expected=50,
        attempts=3
    )
