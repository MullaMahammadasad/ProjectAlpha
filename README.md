# Project Alpha

**An experimental framework for evolutionary code optimization.**

Project Alpha explores whether Large Language Models (LLMs), evolutionary search, program analysis, and automated evaluation can work together to discover better-performing algorithms.

The project combines LLM-generated candidate programs, structured code mutations, fitness evaluation, persistent evolutionary archives, and sandboxed execution.

It is inspired by research directions such as AlphaEvolve, but it is an independent experimental implementation — **not a reproduction of DeepMind's AlphaEvolve system.**

---

## Current Status

**Development stage:** Experimental research prototype  
**Implemented:** Phases 1–6  
**Primary benchmark:** Packing 26 non-overlapping circles inside a unit square  
**Language:** Python 3.12  
**Execution isolation:** Docker  
**Persistent archive:** SQLite with WAL mode

The architecture and test infrastructure are implemented, but the central research hypothesis has not yet been established: that evolutionary search can consistently outperform simpler search strategies under equal evaluation budgets.

A passing test suite demonstrates implementation correctness against the tested cases. It does not establish research superiority.

---

## Research Objective

The central question is:

> Can an evolutionary system use LLM-guided program generation, structured mutations, and persistent selection to discover better solutions than independent candidate generation or simpler optimization strategies?

Project Alpha is designed to investigate this through controlled experiments rather than relying on individual impressive-looking outputs.

The intended comparisons include:

- IID Random Search
- Sequential Greedy Search
- Evolutionary Archive Search

Experiments are designed around equal evaluation budgets, multiple random seeds, reproducibility, and separate training, development, and holdout evaluation.

---

## Primary Optimization Problem

### 26-Circle Packing

The current Phase 6 benchmark is a geometric optimization problem.

Place exactly 26 circles inside a unit square while maximizing the sum of their radii.

Mathematically:

\[
\max \sum_{i=1}^{26} r_i
\]

Subject to the following constraints:

**Positive radii**

\[
r_i > 0
\]

**Containment inside the unit square**

\[
r_i \leq x_i \leq 1-r_i
\]

\[
r_i \leq y_i \leq 1-r_i
\]

**No overlapping circles**

\[
(x_i-x_j)^2+(y_i-y_j)^2
\geq (r_i+r_j)^2
\]

for every pair of distinct circles.

The evaluator checks all 325 unique circle pairs, boundary containment, numeric validity, and the number of circles.

The implementation uses a documented numerical tolerance and rejects invalid numeric values, including NaN and infinity.

### Benchmark target

A reference objective around **2.635–2.636** is used as a research target.

This is a target, not a result achieved by Project Alpha.

The current scaffold baseline has a total radius of **2.08**. Improving this baseline and demonstrating that improvements survive independent holdout evaluation remain important experimental goals.

---

## Architecture

Project Alpha is divided into independent components.

| Component | Responsibility |
|---|---|
| `core/` | Problem contracts and evaluation interfaces |
| `sandbox/` | Isolated candidate execution |
| `adapters/` | Problem-specific benchmark implementations |
| `generation/` | LLM integration and structured candidate generation |
| `archive/` | Persistent candidate storage and evolutionary selection |
| `evolution/` | Search strategies, mutations, analysis, and experiment execution |
| `tests/` | Unit, integration, security, and benchmark tests |
| `analysis/` | Benchmark analysis and result summarization |
| `data/` | Baseline data and validation evidence |

### 1. Problem-independent evaluation

The core evaluation layer separates optimization problems from the evolutionary engine.

It provides common candidate, case, and evaluation-result contracts.

This allows new problem adapters to be introduced without rewriting the entire search system.

### 2. Sandboxed execution

Generated programs are untrusted.

Candidate execution uses Docker isolation with restrictions including:

- Network disabled.
- Read-only container filesystem.
- Non-root execution.
- Dropped Linux capabilities.
- No privilege escalation.
- CPU, memory, process, and execution-time limits.
- Restricted temporary storage.

The host retains control of evaluation and scoring. Candidate programs do not receive the hidden evaluation dataset or the project's full workspace.

**Security disclaimer:** Docker provides defense in depth, not a mathematically guaranteed security boundary. This prototype should not be treated as a hardened multi-tenant execution service.

### 3. LLM-guided generation

The generation layer supports:

- Gemini-based candidate generation.
- Multiple model/provider fallback.
- Structured `EVOLVE-BLOCK` replacement.
- AST-based structural hashing.
- Candidate deduplication.
- Bounded repair attempts.
- Secret redaction.

The goal is to make generated changes controlled and measurable rather than allowing unrestricted source-code replacement.

### 4. Persistent evolutionary archive

The archive uses SQLite in WAL mode.

It stores:

- Experiment runs.
- Candidate programs.
- Evaluation results.
- Fitness values.
- Structural feature cells.
- Candidate lineage.
- Daily usage and quota information.

It also supports champion selection, diverse niche elites, parent sampling, lineage inspection, and cross-restart AST deduplication.

Failed evaluations are retained without assigning them valid fitness scores.

### 5. Evolution and experiment analysis

The evolution layer implements:

- IID Random Search.
- Sequential Greedy Search.
- Archive-based Evolution.
- Parent selection.
- Candidate feedback.
- Numeric constant perturbation.
- Checkpointing and resume.
- Interrupted evaluation recovery.
- Equal-budget verification.
- At-most-once holdout evaluation.
- Bootstrap confidence intervals.
- Paired statistical comparisons.
- Lineage and cycling analysis.

---

## Technology Stack

- **Python 3.12** — core implementation.
- **SQLite WAL** — persistent evolutionary archive.
- **Docker Engine** — candidate isolation.
- **WSL2 / Ubuntu** — Linux execution environment on Windows.
- **Google Gemini API** — LLM candidate generation.
- **AST** — source-code analysis and structural deduplication.
- **pytest** — automated testing.
- **NumPy / scikit-learn** — used in earlier experimental components where applicable.

The candidate sandbox uses Python's standard library and does not depend on SciPy being installed inside the container.

---

## Project Validation

The project has undergone multiple rounds of implementation and testing.

| Area | Status |
|---|---|
| Baseline benchmark infrastructure | Implemented |
| Generic evaluation contracts | Implemented |
| Docker sandbox | Implemented and tested |
| Adversarial candidate tests | Implemented |
| LLM candidate generation | Implemented |
| SQLite evolutionary archive | Implemented |
| Circle-packing adapter | Implemented |
| Evolution strategies and checkpointing | Implemented |
| Statistical analysis utilities | Implemented |
| Equal-budget experiment verification | Implemented |

**Latest recorded full test result: 236 passed.**

This is a software validation result, not evidence that the evolutionary algorithm has beaten its baselines.

### An important baseline finding

In the earlier sorting benchmark, Python's built-in `sorted()` outperformed the best custom QuickSort-family candidate by approximately 42.3 times under the tested configuration.

That result is intentionally retained as evidence rather than hidden.

A serious optimization system must be able to demonstrate when a simpler existing solution is better.

---

## Requirements

- Python 3.12
- Git
- Docker Engine
- WSL2 with Ubuntu 24.04 (for the tested Windows environment)
- Gemini API key for live LLM generation

The API key must be stored locally in an environment file and must never be committed to Git.

---

## Running Tests

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run the complete test suite:

```powershell
python -m pytest -q
```

Run the circle-packing tests:

```powershell
python -m pytest tests/test_phase6_circle_packing.py -v
```

Run the evolution runner tests:

```powershell
python -m pytest tests/test_phase6_evolution_runner.py -v
```

Some integration tests require the Docker sandbox image and a working Docker Engine.

---

## Research Limitations

Project Alpha is still an experimental system.

Known limitations and open research questions include:

1. **No demonstrated evolutionary advantage yet.** The framework needs completed, reproducible equal-budget experiments before claiming that evolution outperforms the baselines.

2. **Benchmark generalization is not established.** The circle-packing train, development, and holdout splits use different initialization seeds on the same geometric problem. They are not independent geometric problem instances.

3. **LLM generation depends on external providers.** API availability, quota limits, model changes, and latency can affect experiments.

4. **Sandbox security is not absolute.** Container isolation reduces risk but does not eliminate all possible vulnerabilities.

5. **Statistical evidence is essential.** A single successful run is insufficient to establish an optimization improvement.

6. **The second optimization domain remains future work.** The architecture is intended to support additional problems, but generality must be demonstrated experimentally.

---

## Roadmap

- [x] Phase 1 — Baseline benchmark and validation.
- [x] Phase 2 — Generic evaluation architecture.
- [x] Phase 3 — Hardened Docker sandbox.
- [x] Phase 4 — Structured LLM candidate generation.
- [x] Phase 5 — Persistent SQLite evolutionary archive.
- [x] Phase 6 — Circle-packing benchmark and controlled evolution runner.
- [ ] Complete and analyze equal-budget benchmark experiments.
- [ ] Establish reproducible improvements on locked holdout data.
- [ ] Phase 7 — Validate the architecture on a second optimization domain.
- [ ] Phase 8 — Evaluate cloud execution requirements if justified.

---

## Research Philosophy

Project Alpha prioritizes measurable improvements over impressive demonstrations.

A candidate is not considered better merely because it was generated by an LLM, has more complicated code, or achieves a higher score on a training case.

A credible improvement must:

- Pass correctness and invariant checks.
- Be reproducible.
- Survive independent holdout evaluation.
- Be compared under equivalent evaluation budgets.
- Have supporting statistical evidence.

The objective is not simply to generate code.

**The objective is to build a system that can experimentally establish whether its generated code is actually better.**

---

## Repository

GitHub: https://github.com/MullaMahammadasad/ProjectAlpha

## License

No open-source license has been declared yet. Until a license is added to the repository, the project should not be assumed to grant permission for unrestricted reuse, modification, or redistribution.
