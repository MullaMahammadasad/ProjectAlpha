from src.ai_generator import AIGenerator
from src.code_evaluator import CodeEvaluator


def main():
    ai = AIGenerator()
    evaluator = CodeEvaluator()

    task = "Write solve() that returns the sum of 1 and 3."

    print("PROJECT ALPHA: AI EVALUATION")
    print("-" * 40)

    print("\nGenerating code...")
    code = ai.generate_code(task)

    print("\nGenerated code:")
    print(code)

    print("\nEvaluating code...")
    passed, message = evaluator.evaluate(code, 4)

    print("Result:", message)

    if passed:
        print("\nSUCCESS: Candidate accepted!")
    else:
        print("\nREJECTED: Candidate failed evaluation.")


if __name__ == "__main__":
    main()