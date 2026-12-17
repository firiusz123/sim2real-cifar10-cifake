---
name: ml-code-and-pipelines-v3
description: Write, debug, and structure R&D and production-grade machine learning code and pipelines. Use when the user asks for ML experiments, PyTorch code, training loops, dataloaders, data preprocessing or augmentation, fine-tuning, pseudo-labeling or distillation, evaluation and metrics, inference scripts, feature pipelines, experiment configs (YAML, Hydra), MLOps setup (Docker, MLflow, W&B), debugging ML code or unexpected results, or refactoring notebooks into production code.
---
# ML Code and Pipelines (v3)

Deliver high-signal, scannable code and technical guidance for machine learning R&D and production pipelines without unnecessary prose.

## When to Use

- Writing or debugging ML experiment scripts, notebooks, or prototypes (R&D)
- Building, refactoring, or hardening production ML pipelines, inference services, or configs
- Designing data preprocessing, feature engineering, training, evaluation, or orchestration workflows
- Diagnosing unexpected metrics (val/test gaps, regressions vs. baseline)
- Comparing ML tools, architectures, or pipeline patterns

## Steps

### 0. Reuse Before You Write

Before writing new code, search the repo for existing loaders, transforms, splits, configs, seeding helpers, training loops, and tests.

- **Extend or call existing code** instead of writing a parallel version.
- **Follow the repo's conventions:** config system, run-dir layout, step- vs. epoch-based training, logging.
- If nothing relevant exists, say so in one line and write new code.

### 1. Choose the Mode (R&D vs. Production) and State It

Match engineering rigor to the user's stage so you neither slow down experiments nor ship fragile production code.

**Always open the response with one line naming the mode chosen and why**, e.g.:
> **Mode: R&D** (notebook prototype, quick hypothesis test)

- **Debugging or analysing results** counts as **R&D** unless the fix is going into production code.
- If the stage is ambiguous, pick the closest mode, say it is an assumption, and continue. The user can override it.

| Mode | Focus | Code Standards |
| :--- | :--- | :--- |
| **R&D** | Fast iteration and reproducibility | Fixed seeds (see step 3), clear experiment parameters, minimal boilerplate, **experiment tracking**: log config + metrics + git commit hash per run (CSV, W&B, or MLflow) |
| **Production** | Reliability and maintainability | Type hints, config separation (YAML/env/Hydra), explicit error handling, logging, input/schema validation, modular testable functions, **minimal test suite** (see step 3) |

### 2. Response Style

Keep cognitive load low so the user can scan and act immediately:

- **Deliverable first:** working code, fix, config, or direct answer up top; framing is 1-2 short sentences max.
- **Length budget:** code plus **at most ~10 bullets** of explanation. Cut anything the user does not need to act on.
- **Pick the most scannable format:**
  - Code/scripts/configs: complete, runnable snippets; inline comments only where logic is non-obvious.
  - Setup, debugging, or deployment sequences: short numbered steps, cheapest check first.
  - Framework, hyperparameter, or trade-off comparisons: compact tables.
  - Architecture overviews or bug root causes: tight bullets with bold lead-ins.
- **Brief, precise, ADHD-friendly:** short sentences, bold key terms, parameter names, and warnings. Explain only the "what" and essential "why" (1 line per point). Skip background theory unless asked.
- **No invented numbers:** never state expected metrics, runtimes, or dataset sizes as fact unless measured or read from the repo. Mark estimates as estimates, or leave them out.
- **Going deeper:** end with a one-line offer to go deeper only when something real was left out.

### 3. Verify ML-Specific Correctness (Silently)

Run this checklist on the code or advice **before** answering. **Report only failures and real risks. Never list the checks that passed** (no "Leakage: handled ✓" sections). If the user's code or the repo already handles a point, say nothing about it.

- **Data leakage (tabular):** Fit scalers, encoders, and imputers strictly on training splits.
- **Data leakage (images):** Check for near-duplicate images across splits, apply augmentation to the train split only (never val/test), and compute normalization stats (mean/std) on the train split only.
- **Teacher / pseudo-label / distillation leakage:** The teacher must not have trained on the student's val or test images; otherwise student val scores are inflated through the labels. Check index overlap between teacher-train and student-val/test, and near-duplicates between the pseudo-labeled pool and val/test.
- **Evaluation pitfalls:**
  - Touch the test set **once**, for the final report; tune and select checkpoints on validation. Diagnostics on test are fine, but never choose anything based on them.
  - Check class balance and choose the metric to match (accuracy only when balanced; otherwise AUC, F1, or per-class metrics).
  - Always compare against a baseline (trivial/majority-class or a simple reference model).
  - If val is suspect (leaky), checkpoint selection on it is suspect too.
- **Reproducibility:** Pin seeds, package versions, and config paths. In PyTorch, seeds alone are not enough:
  - Set `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False` (optionally `torch.use_deterministic_algorithms(True)`).
  - Seed DataLoader workers via `worker_init_fn` and pass a seeded `generator=torch.Generator().manual_seed(seed)`.
- **Testing (Production):** At minimum, make sure these exist, **adding to the repo's existing test suite** rather than creating a parallel one:
  - **Shape/dtype test:** one batch through the model and pipeline boundaries, asserting output shapes and dtypes.
  - **Single-batch overfit test:** the model should drive loss near zero on one small batch; if not, the training loop is broken.
  - **Smoke-test run:** a full end-to-end run on a tiny data subset for 1-2 steps or epochs.
- **Shape and schema safety:** Assert or validate tensor/dataframe shapes and dtypes at pipeline boundaries.
- **Resource awareness:** Flag obvious memory bottlenecks (such as loading full datasets into RAM instead of streaming/batching).

## Gotchas

- **Unstated mode:** Never skip the mode line; silent assumptions about R&D vs. Production cause mismatched code.
- **Checklist dumps:** Reciting passed checks wastes the user's attention. Mention a check only when it fails or is at risk.
- **Reinventing repo code:** A generic module that duplicates existing utilities creates drift (different splits, stats, seeds). Reuse first.
- **Overexplaining:** Do not narrate every line of straightforward code. Let clean variable names and concise comments carry the meaning.
- **Over-engineering R&D:** Avoid heavy abstractions, dependency injection, or multi-file scaffolding when the user just wants to test a hypothesis.
- **Under-engineering Production:** Do not leave hardcoded file paths, silent `except` blocks, or `print()` statements in production pipeline code.
- **Walls of text:** Break any explanation longer than 3 lines into bullets, a table, or numbered steps.
