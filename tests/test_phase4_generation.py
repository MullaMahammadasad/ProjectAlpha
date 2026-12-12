"""Phase 4 tests for redaction, EVOLVE-BLOCKs, AST dedup, LLM fallback, and bounded repair."""

from __future__ import annotations

import types
import pytest

from core import EvalStatus, Evaluator
from generation import (
    CandidateGenerator,
    GeminiProvider,
    LLMResponse,
    MultiProviderLLMClient,
    OpenAICompatibleProvider,
    ScaffoldError,
    SecretRedactor,
    apply_block_replacement,
    ast_hash,
    extract_code_from_llm_response,
    extract_evolve_blocks,
    generate_and_evaluate,
    probe_provider,
    verify_scaffold_unchanged,
)
from sandbox import DockerSandboxBackend, DockerSandboxConfig
from tests.phase3_fixtures import ProbeProblem

SCAFFOLD = """# Header stays frozen
VALUE = 1

# EVOLVE-BLOCK-START:main
def candidate_main(_data):
    return False
# EVOLVE-BLOCK-END:main

# Footer stays frozen
"""


class ScriptedProvider:
    name = "mock"
    model = "mock-1"

    def __init__(self, responses: list[object]) -> None:
        self._items = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, system_prompt=None, temperature: float = 0.4) -> LLMResponse:
        del system_prompt, temperature
        self.prompts.append(prompt)
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(text=str(item), provider=self.name, model=self.model, input_tokens=10, output_tokens=5)


def test_secret_redactor_masks_tokens_and_literals(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFakeKey12345678901234567890")
    redactor = SecretRedactor(("custom-secret-literal",))
    raw = "key=AIzaSyFakeKey12345678901234567890 Bearer sk-abc1234567890xyz custom-secret-literal"
    masked = redactor.redact(raw)
    assert "AIza" not in masked and "sk-abc" not in masked and "custom-secret-literal" not in masked
    assert "[REDACTED]" in masked


def test_evolve_block_extraction_splice_and_strict_scaffold():
    blocks = extract_evolve_blocks(SCAFFOLD)
    assert [b.name for b in blocks] == ["main"]
    body = extract_code_from_llm_response("```python\ndef candidate_main(_data):\n    return True\n```")
    patched = apply_block_replacement(SCAFFOLD, body, block_name="main")
    verify_scaffold_unchanged(SCAFFOLD, patched)
    assert "return True" in patched
    with pytest.raises(ScaffoldError):
        verify_scaffold_unchanged(SCAFFOLD, patched.replace("VALUE = 1", "VALUE = 2"))
    with pytest.raises(ScaffoldError):
        extract_evolve_blocks("# EVOLVE-BLOCK-START\nx = 1\n")

    full_echo_gen = CandidateGenerator(
        ScriptedProvider([patched.replace("VALUE = 1", "VALUE = 9"), patched])
    )
    out = full_echo_gen.generate_candidate(SCAFFOLD, task_description="echo check")
    assert out.status == "READY" and out.repairs_used == 1 and "VALUE = 1" in out.artifact.source_code


def test_ast_hash_dedup_ignores_comments_docstrings_and_formatting():
    a = apply_block_replacement(SCAFFOLD, "def candidate_main(_data):\n    return True\n")
    b = apply_block_replacement(
        SCAFFOLD,
        'def   candidate_main( _data ):\n    """Docstring ignored."""\n    # comment\n    return   True\n',
    )
    c = apply_block_replacement(SCAFFOLD, "def candidate_main(_data):\n    return False\n")
    assert ast_hash(a) == ast_hash(b)
    assert ast_hash(a) != ast_hash(c)


def test_generator_enforces_signature_and_bounded_max_2_repairs():
    gen = CandidateGenerator(
        ScriptedProvider([
            "def candidate_main(:\n    pass",
            "async def candidate_main(x):\n    return True",
            "def candidate_main(x):\n    return True",
        ]),
        max_repairs=2,
    )
    out = gen.generate_candidate(SCAFFOLD, task_description="Return True", feedback="key=sk-secret999999999999")
    assert out.status == "READY" and out.attempts == 3 and out.repairs_used == 2
    assert "sk-secret" not in gen.llm_client.prompts[0]

    fail_gen = CandidateGenerator(
        ScriptedProvider([
            "def candidate_main(a, b): return True",
            "def candidate_main(*, req): return True",
            "def candidate_main(): return True",
            "def candidate_main(x): return True",
        ]),
        max_repairs=2,
    )
    failed = fail_gen.generate_candidate(SCAFFOLD, task_description="Return True")
    assert failed.status == "FAILED" and failed.artifact is None and failed.attempts == 3


def test_generator_dedup_skips_evaluator():
    seen: set[str] = set()
    gen = CandidateGenerator(
        ScriptedProvider(["def candidate_main(x): return True", "def candidate_main(x):\n    # dup\n    return True"])
    )
    class NoEval:
        def evaluate(self, *args, **kwargs):
            raise AssertionError("Duplicate AST hash must not be evaluated.")
    first = gen.generate_candidate(SCAFFOLD, task_description="t", seen_hashes=seen)
    assert first.status == "READY"
    outcome, ev = generate_and_evaluate(gen, ProbeProblem(), NoEval(), SCAFFOLD, task_description="t", seen_hashes=seen)
    assert outcome.status == "DUPLICATE" and outcome.duplicate is True and ev is None


def test_multi_provider_fallback_usage_ledger_and_probe_redaction():
    def fake_gemini_factory(_key):
        class FakeModels:
            def generate_content(self, **_kw):
                raise RuntimeError("429 RESOURCE_EXHAUSTED for AIzaSySecretToken1234567890")
        return types.SimpleNamespace(models=FakeModels())

    def fake_post(url, headers=None, json=None, timeout=None):
        del url, headers, json, timeout
        return types.SimpleNamespace(
            status_code=200,
            text="ok",
            json=lambda: {"choices": [{"message": {"content": "def candidate_main(x): return True"}}], "usage": {"prompt_tokens": 12, "completion_tokens": 8}},
        )

    g = GeminiProvider(api_key="AIzaSySecretToken1234567890", client_factory=fake_gemini_factory)
    o = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="qwen", api_key="sk-local1234567890", post_fn=fake_post)
    client = MultiProviderLLMClient([g, o])
    resp = client.generate("hello sk-promptsecret123456")
    assert resp.provider == "openai_compatible"
    assert client.ledger.requests_made == 2 and client.ledger.quota_errors == 1
    assert client.ledger.input_tokens == 12 and client.ledger.output_tokens == 8
    assert "AIzaSySecretToken" not in client.ledger.errors[0]

    probed = probe_provider(ScriptedProvider([RuntimeError("leak AIzaSySecretToken1234567890")]))
    assert probed["ok"] is False and "AIzaSySecretToken" not in probed["error"]


def test_docker_eval_valid_decorated_noncallable_and_no_runtime_repair():
    evaluator = Evaluator(DockerSandboxBackend(DockerSandboxConfig(default_timeout_s=15.0)))
    gen = CandidateGenerator(
        ScriptedProvider([
            "def candidate_main(_data):\n    return True",
            "@(lambda _fn: 123)\ndef candidate_main(_data):\n    return True",
            "def candidate_main(_data):\n    return False",
        ])
    )
    out1, ev1 = generate_and_evaluate(gen, ProbeProblem(), evaluator, SCAFFOLD, task_description="pass")
    assert out1.status == "READY" and ev1 is not None and ev1.passed is True

    out2, ev2 = generate_and_evaluate(gen, ProbeProblem(), evaluator, SCAFFOLD, task_description="decorated")
    assert out2.status == "READY" and ev2 is not None
    assert ev2.passed is False and ev2.status == EvalStatus.BUILD_ERROR

    out3, ev3 = generate_and_evaluate(gen, ProbeProblem(), evaluator, SCAFFOLD, task_description="runtime fail")
    assert out3.status == "READY" and out3.attempts == 1 and ev3 is not None
    assert ev3.passed is False and ev3.status == EvalStatus.CORRECTNESS_FAIL