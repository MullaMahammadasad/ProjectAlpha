"""Structured candidate generation, redaction, AST dedup, and repair."""

from .ast_tools import ast_hash, canonicalize_ast, validate_python_syntax
from .blocks import (
    EvolveBlock, ScaffoldError, apply_block_replacement,
    extract_code_from_llm_response, extract_evolve_blocks, verify_scaffold_unchanged,
)
from .generator import CandidateGenerator, GenerationOutcome, generate_and_evaluate
from .llm_client import (
    GeminiProvider, LLMProvider, LLMQuotaError, LLMResponse,
    MultiProviderLLMClient, OpenAICompatibleProvider, UsageLedger, probe_provider,
)
from .redactor import SecretRedactor

__all__ = [
    "CandidateGenerator", "EvolveBlock", "GeminiProvider", "GenerationOutcome",
    "LLMProvider", "LLMQuotaError", "LLMResponse", "MultiProviderLLMClient",
    "OpenAICompatibleProvider", "ScaffoldError", "SecretRedactor", "UsageLedger",
    "apply_block_replacement", "ast_hash", "canonicalize_ast",
    "extract_code_from_llm_response", "extract_evolve_blocks", "generate_and_evaluate",
    "probe_provider", "validate_python_syntax", "verify_scaffold_unchanged",
]