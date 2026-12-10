# Project Alpha — Phase 1A Experiment Artifact Inventory

Frozen baseline recorded on **2026-12-10**. All files below are preserved unmodified from Phase 0–1.

| Artifact | Evidence Tier | Size / Pattern Setup | Seed / Metadata | SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `phase0_benchmark_results.json` | Exploratory | Sizes: 500, 1000, 2000; 5 patterns | `Phase 0 Baseline Benchmark` | `D5C7FB962D738B7FAABED015272FE3BA1E2EC503B15EC89BFA9D0BC3824A7184` |
| `phase0_benchmark_results.csv` | Exploratory | Tabular export of above | `Phase 0 Baseline Benchmark` | `DB2EB7FFA340D58EBC459D8E092B149D6F31C770B59391B3D1A4DD39444C157B` |
| `phase0_v2_results.json` | Exploratory / Tuning | Sizes: 500, 1000, 2000; independent replicates | `Phase 0.2 Independent Benchmark` | `F8D707FB0BDE9F7E35834116C37A5014915015287E247AF935C9687258878765` |
| `phase0_v2_results.csv` | Exploratory / Tuning | Tabular export of above | `Phase 0.2 Independent Benchmark` | `81766F14D14D2B851BC2F84862EF1475C1116E1DA4F1160769505BFA07D37447` |
| `phase0_mixed_selector_results.json` | Exploratory | Sizes: 250, 500, 750, 1000, 1250; 15 repeats (125 datasets) | `Phase 0 Mixed Selector Test` | `51C243C08F0AE19190159A3F455552BC950B58F94AFCEEFC8D5440448EEFAA7C` |
| `phase0_mixed_selector_results.csv` | Exploratory | Tabular export of above | `Phase 0 Mixed Selector Test` | `ED96E9DA1BC9BAB18BE6A40B0BAAF301104331995F0AA5F34B0CDF138D4EF394` |
| `exhaustive_search_results.json` | Exploratory (Superseded) | 100 configs; size 1000; 3 replicates; 5 repeats | `seed=42` (known sorted/reverse replicate duplication flaw) | `FCC3C610623B7056546F42C13CB163AE4EF81B10667CFDD944C8B7D0A898AD79` |
| `exhaustive_validation_v2.json` | Tuning / Candidate Selection | 100 configs; size 1000; 5 replicates; 7 repeats | `seed=20261209` (candidates in worker, baselines in main process) | `5E393F1DF961E833582EE9E85C72F9B468F826AF8BB61B6A671264A9A3018AF0` |
| `finalist_validation.json` | Holdout (Single Seed/Size) | 5 finalists + 3 baselines; size 2000; 5 patterns x 5 replicates; 7 repeats (200 evals) | `random_seed=20270101` (same worker path; paired by replicate) | `BC8D2B68D1F5748920246972A71978DF3738231AA22DEAD3355377EBE0CC1471` |
| `alpha_results.json` | Exploratory | Early arithmetic/selector prototype log | Legacy | `4C1B0FB99919F380CFDD7242FBEBDC1452FFB0D12D8E4F75C66C5C01EFBCA1AB` |
| `alpha_model.pkl` | Exploratory | Legacy ML selector artifact v1 | Legacy | `CC2C6E7BD10BA8C83BBA579EF5ED3ADB199697D43A8DFA50986A6AF07B30EF1E` |
| `alpha_model_v2.pkl` | Exploratory | Legacy ML selector artifact v2 | Legacy | `C67D5A476810971839B5DFE465B558B34CE62F6FCD54129E8B8A98794703BB17` |
| `learning_history.csv` | Exploratory | Legacy selector training history v1 | Legacy | `AF47BB8A73EF5E223079157A8DE5B5D072539BBBF5F6AA01BCE6E9C195CC399F` |
| `learning_history_v2.csv` | Exploratory | Legacy selector training history v2 | Legacy | `8ECC8F8BFC73470ACBC8A67DA9C448BF53B59E4B25AD83217C63DE4D4AA07904` |
| `learning_history_v3.csv` | Exploratory | Legacy selector training history v3 | Legacy | `69BD0C633F122750D7D5F03AA7A3F0B4CE24B6BB311F1530D5C6469FF79C1352` |

## Recorded Phase 1A Verdict
- The QuickSort-family 100-configuration space (`5 x 2 x 5 x 2`) was exhaustively evaluated and its top 5 finalists were tested against baselines on fresh holdout data (`random_seed=20270101`, `dataset_size=2000`).
- **Result:** `Python sorted()` won **5/5 patterns** (`0.0339 ms` overall median vs. `1.4345 ms` for the best custom finalist, ~42.3x faster). No further runs will tune these 100 QuickSort parameters.
