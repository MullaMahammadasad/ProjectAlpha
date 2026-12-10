
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

DEFAULT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]

MODEL_LIST = os.getenv("GEMINI_MODELS")

MODELS = (
    [m.strip() for m in MODEL_LIST.split(",") if m.strip()]
    if MODEL_LIST
    else DEFAULT_MODELS
)

RETRYABLE_CODES = {404, 408, 429, 500, 502, 503, 504}


class AIGenerator:
    def __init__(self):
        if not API_KEY:
            raise ValueError("GEMINI_API_KEY is missing")

        self.client = genai.Client(api_key=API_KEY)
        self.last_model = None

    def generate_code(self, task: str) -> str:
        prompt = f"""
You are the code-generation engine of Project Alpha.

Task:
{task}

Rules:
1. Return Python code only.
2. Do not use file, network, or operating-system operations.
3. Do not install packages.
4. Do not include Markdown code fences.
5. Include a function named solve().
6. Keep the solution simple and testable.
"""

        failures = []

        for model in MODELS:
            print(f"\nTrying model: {model}")

            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                if not response.text:
                    raise RuntimeError("Empty response from model")

                self.last_model = model
                print(f"Success using: {model}")

                return response.text.strip()

            except Exception as error:
                status = getattr(error, "code", None)

                if status is not None and status not in RETRYABLE_CODES:
                    raise RuntimeError(
                        f"Non-retryable API error ({status}): {error}"
                    ) from error

                failures.append(f"{model}: {error}")
                print(f"Model failed: {error}")
                print("Switching to next model...")

        raise RuntimeError(
            "All Gemini models failed:\n" + "\n".join(failures)
        )


if __name__ == "__main__":
    ai = AIGenerator()

    code = ai.generate_code(
        "Write solve() that returns the sum of numbers from 1 to 100."
    )

    print("\n--- GENERATED CODE ---")
    print(code)
