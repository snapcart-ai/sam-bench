# SAM-Bench Evaluation Infrastructure

A CLI tool and adapter system for running any model against the SAM-Bench benchmark and producing scored results. Required for the arXiv paper (baseline LLM results) and for community usability.

## Quick Start

```bash
# Run random baseline (absolute floor)
python eval_sam_bench.py --backend baseline --model random --max-tasks 50

# Run heuristic baseline (rule-based)
python eval_sam_bench.py --backend baseline --model heuristic --max-tasks 50

# Run an API model (OpenAI, vLLM, Ollama)
python eval_sam_bench.py --backend api --model gpt-4o-mini --api-key $OPENAI_API_KEY

# Run a local HuggingFace model
python eval_sam_bench.py --backend huggingface --model meta-llama/Llama-2-7b-hf --device cuda

# Save results and submit to leaderboard
python eval_sam_bench.py --backend baseline --model heuristic --output-dir results/ --submit-leaderboard
```

## Architecture

```
eval_sam_bench.py (CLI)
  -> SAMBenchDataset.load() + filter()          [existing benchmarks/sam_bench/]
  -> get_adapter(backend, **kwargs)              [adapters/__init__.py]
      -> adapter.predict(task) for each task
          BaselineAdapter: operates directly on structured data
          HuggingFaceAdapter / APIAdapter:
            -> build_prompt(task_type, input_data)     [prompts/templates.py]
            -> adapter.generate(prompt)                 [model inference]
            -> parse_prediction(task_type, raw_text)    [parsing/output_parser.py]
  -> Evaluator.evaluate_batch(tasks, predictions)  [existing evaluator.py]
  -> ResultsReporter.print_summary() + save()
  -> Leaderboard.submit() (optional)
```

## Directory Structure

```
evaluation/
├── __init__.py                    # Package init
├── eval_sam_bench.py              # CLI entry point
├── EVALUATION.md                  # This file
├── adapters/
│   ├── __init__.py                # Adapter registry + get_adapter()
│   ├── base.py                    # BaseAdapter ABC
│   ├── baseline.py                # Random + heuristic baselines
│   ├── huggingface.py             # Local HF transformers models
│   └── api.py                     # OpenAI-compatible API
├── prompts/
│   ├── __init__.py
│   ├── formatting.py              # Input data -> readable text helpers
│   └── templates.py               # 8 per-task-type prompt templates
├── parsing/
│   ├── __init__.py
│   └── output_parser.py           # JSON extraction + fallback parsing
├── reporting/
│   ├── __init__.py
│   └── reporter.py                # Console summary + JSON file output
└── tests/
    └── test_evaluation.py         # 28 unit tests
```

## Components

### Adapters (`adapters/`)

All adapters inherit from `BaseAdapter` (ABC) and implement `generate(prompt) -> str`. The `predict(task)` template method handles the full pipeline: prompt building, generation, and output parsing.

| Adapter | Backend | Description |
|---------|---------|-------------|
| `BaselineAdapter` | `baseline` | Random or heuristic predictions (no LLM) |
| `APIAdapter` | `api` | OpenAI-compatible `/v1/chat/completions` endpoint |
| `HuggingFaceAdapter` | `huggingface` | Local `AutoModelForCausalLM` inference |

**Adapter Registry:**

```python
from evaluation.adapters import get_adapter

adapter = get_adapter("baseline", model="heuristic")
adapter = get_adapter("api", model="gpt-4o-mini", api_key="...")
adapter = get_adapter("huggingface", model="./models/sam-1-base", device="cuda")
```

### Baselines (`adapters/baseline.py`)

Two strategies, both operate directly on structured data (no prompt/parse round-trip):

- **`random`**: Valid-shaped random predictions. Shuffled product IDs, random sentiment, random trend. Establishes the absolute floor (~30 overall score).
- **`heuristic`**: Simple rules per task type. Sort by rating, check budget, detect price trends, keyword-match intent. Replicates simplified scoring logic from `tasks.py` (~84 overall score).

### Prompts (`prompts/`)

**`formatting.py`** — Pure functions for readable text serialization:
- `format_product(product, compact=False)` — single product
- `format_product_list(products, compact=True)` — product catalog
- `format_review_list(reviews)` — reviews with rating/sentiment
- `format_user_profile(profile)` — user profile with budget/preferences
- `format_price_history(history, sample_every=1)` — price series (auto-samples for >30 entries)
- `format_preferences(prefs)` — key-value preference list

**`templates.py`** — 8 prompt templates (one per task type). Each template:
1. Sets the role ("You are a shopping assistant AI")
2. Presents input data using formatters
3. Shows the exact JSON schema expected (using the same key names the Evaluator checks)
4. Lists valid enum values where applicable

### Output Parser (`parsing/output_parser.py`)

Four strategies tried in order:
1. **Direct JSON parse** — `json.loads(text.strip())`
2. **Code fence extraction** — regex for ` ```json ... ``` `
3. **Brace extraction** — find outermost `{ ... }`, fix trailing commas and single quotes
4. **Task-type fallback** — regex for key values from free text (e.g., find "buy_now"/"wait" for price_analysis)

Returns `{}` if all strategies fail (scored as 0 by the evaluator, never crashes).

### Reporter (`reporting/reporter.py`)

- `print_summary()` — formatted console output with ASCII bar charts per category/difficulty
- `save_results(output_dir)` — detailed JSON with per-task scores, run config, timestamp

## CLI Reference

```
python eval_sam_bench.py [OPTIONS]
```

| Flag | Description | Default |
|------|-------------|---------|
| `--backend` | Model backend: `baseline`, `api`, `huggingface` | Required |
| `--model` | Model name/path | Required |
| `--split` | Dataset split: `train`, `validation`, `test` | `test` |
| `--task-types` | Filter to specific task types | All |
| `--difficulties` | Filter to specific difficulties | All |
| `--max-tasks` | Maximum number of tasks | All |
| `--output-dir` | Directory to save results JSON | None |
| `--submit-leaderboard` | Submit results to leaderboard | False |
| `--api-base` | API base URL | `$OPENAI_API_BASE` |
| `--api-key` | API key | `$OPENAI_API_KEY` |
| `--device` | HF model device | `auto` |
| `--dtype` | HF model dtype | `auto` |
| `--temperature` | Sampling temperature | `0.0` |
| `--seed` | Random seed | `42` |

## Baseline Results

| Model | Overall Score | Easy | Medium | Hard |
|-------|--------------|------|--------|------|
| baseline/heuristic | 84.27 | 75.00 | 91.67 | 80.00 |
| baseline/random | 29.82 | 32.50 | 28.89 | 28.33 |

## Testing

```bash
# Run all 28 tests
python -m pytest evaluation/tests/test_evaluation.py -v
```

Test coverage:
- **Prompts**: all 8 task types produce valid prompts with expected key names
- **Parser**: clean JSON, code-fenced, brace-wrapped, trailing commas, fallbacks, empty/gibberish
- **Baselines**: random and heuristic produce valid shapes for all 8 task types
- **End-to-end**: heuristic beats random, scores in 0-100 range
- **Reporter**: console output format, JSON file creation
- **Adapter registry**: correct types returned, unknown backend raises

## Adding a New Adapter

1. Create `adapters/my_adapter.py` inheriting from `BaseAdapter`
2. Implement `generate(prompt: str) -> str`
3. Optionally implement `setup()` and `teardown()`
4. Register in `adapters/__init__.py`:
   ```python
   from evaluation.adapters.my_adapter import MyAdapter
   _REGISTRY["my_backend"] = MyAdapter
   ```
