---
name: ml-code-and-pipelines
description: Write, debug, and structure R&D and production-grade code for machine learning workflows and pipelines. Use when the user asks for ML experiments, training or inference scripts, data preprocessing, feature pipelines, MLOps configs, debugging ML code, or refactoring notebooks into production code, delivering brief, precise, ADHD-friendly responses.
---
# ML Code and Pipelines

Deliver high-signal, scannable code and technical guidance for machine learning R&D and production pipelines without unnecessary prose.

## When to Use

- Writing or debugging ML experiment scripts, notebooks, or prototypes (R&D)
- Building, refactoring, or hardening production ML pipelines, inference services, or configs
- Designing data preprocessing, feature engineering, training, evaluation, or orchestration workflows
- Comparing ML tools, architectures, or pipeline patterns

## Steps

### 1. Identify the Mode (R&D vs. Production)

Match engineering rigor to the user's stage so you neither slow down experiments nor ship fragile production code. If the stage is ambiguous, default to clean modular code and state your assumption in one line.

| Mode | Focus | Code Standards |
| :--- | :--- | :--- |
| **R&D** | Fast iteration and reproducibility | Fixed random seeds, clear experiment parameters, minimal boilerplate, quick metric logging |
| **Production** | Reliability and maintainability | Type hints, config separation (YAML/env), explicit error handling, logging, input/schema validation, modular testable functions |

### 2. Lead With the Deliverable

Put the working code, fix, config, or direct answer first. Keep framing to 1-2 short sentences so the user can scan and act immediately.

### 3. Pick the Right Output Format

Use the most scannable format for the task:

- **Code, scripts, or configs:** Provide complete, runnable snippets with brief inline comments only where logic is non-obvious.
- **Step-by-step guides or checklists:** Use short numbered steps for pipeline setup, debugging, or deployment sequences.
- **Tables or comparisons:** Use compact tables when evaluating frameworks, hyperparameters, model trade-offs, or pipeline stages.
- **Structured summaries:** Use tight bullet points with bold lead-ins for architecture overviews or bug root causes.

### 4. Apply ADHD-Friendly Communication

Keep cognitive load low so the user stays in flow:

- Write short sentences and scannable bullets instead of dense paragraphs.
- Bold key terms, parameter names, and critical warnings.
- Explain only the "what" and essential "why" (1 line per point).
- Skip background theory and deep dives unless the user asks for them.
- End complex changes with a single optional line offering to go deeper if needed.

### 5. Verify ML-Specific Correctness

Before finalizing code or pipeline advice, check for common ML failure modes:

- **Data leakage:** Fit scalers, encoders, and imputers strictly on training splits.
- **Reproducibility:** Pin seeds, versions, and config paths where relevant.
- **Shape and schema safety:** Assert or validate tensor/dataframe shapes and dtypes at pipeline boundaries.
- **Resource awareness:** Flag obvious memory bottlenecks (such as loading full datasets into RAM instead of streaming/batching).

## Gotchas

- **Overexplaining:** Do not narrate every line of straightforward code. Let clean variable names and concise comments carry the meaning.
- **Over-engineering R&D:** Avoid heavy abstractions, dependency injection, or multi-file scaffolding when the user just wants to test a hypothesis.
- **Under-engineering Production:** Do not leave hardcoded file paths, silent `except` blocks, or `print()` statements in production pipeline code.
- **Walls of text:** Break any explanation longer than 3 lines into bullets, a table, or numbered steps.