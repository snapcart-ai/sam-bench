# SAM-Bench: Shopping Assistant Model Benchmark

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tasks: 1200](https://img.shields.io/badge/tasks-1200-green.svg)]()

A comprehensive benchmark for evaluating AI shopping assistants across **8 task types** and **3 difficulty levels**, with 1,200 curated tasks.

## Quick Start

```python
import sys
sys.path.insert(0, ".")

from sam_bench.tasks import generate_all_tasks
from sam_bench.evaluator import Evaluator
from sam_bench.datasets import SAMBenchDataset

# Load the benchmark dataset
dataset = SAMBenchDataset()
dataset.load()

# Get the test split
test_tasks = dataset.get_split("test")

# Evaluate predictions
evaluator = Evaluator()
result = evaluator.evaluate(test_tasks[0], your_model_prediction)
print(f"Score: {result.score}/100")
```

### Generate tasks from scratch

```bash
python generate_tasks.py
python generate_tasks.py --seed 123 --tasks-per-type 200
```

## Task Taxonomy

| Task Type | Description | Difficulty Scaling | Key Metrics |
|-----------|-------------|-------------------|-------------|
| **Product Recommendation** | Rank products by user preferences | 5 → 15 → 30 candidates | NDCG@5, Relevance F1 |
| **Product Comparison** | Compare products, pick winner | 2 → 3 → 4 products | Winner Accuracy, Attribute Coverage |
| **Review Synthesis** | Summarize reviews with sentiment | 3 → 7 → 12 reviews | ROUGE-L, Sentiment Accuracy |
| **Price Analysis** | Analyze trends, recommend buy/wait | 30 → 60 → 90 days history | Trend Accuracy, Recommendation Accuracy |
| **Purchase Decision** | Decide which product to buy | 2 → 3 → 5 options + user profile | Decision Accuracy, Budget Fit |
| **Attribute Extraction** | Extract structured attributes from text | 2 → 3 → 4+ attributes | Precision, Recall, F1 |
| **Query Understanding** | Parse shopping queries into intent + filters | Simple → compound → complex queries | Intent Accuracy, Filter F1 |
| **Personalization** | Rank candidates for a user profile | 5 → 10 → 20 candidates | NDCG@5, Top Pick Accuracy |

### Difficulty Levels

- **Easy** (400 tasks): Straightforward inputs, fewer candidates, clear signals
- **Medium** (400 tasks): Moderate complexity, multiple factors to weigh
- **Hard** (400 tasks): Complex inputs, many candidates, ambiguous trade-offs

## Evaluation Methodology

### Per-Task Metrics

Each task type has specific metrics:
- **Ranking tasks** (recommendation, personalization): NDCG@5
- **Text generation** (review synthesis): ROUGE-L
- **Classification** (price analysis, purchase decision): Accuracy
- **Extraction** (attributes, queries): Precision / Recall / F1

### Composite Scoring

1. **Task score**: Average of task-specific metrics, scaled 0-100
2. **Difficulty weighting**: Easy × 1.0, Medium × 1.5, Hard × 2.0
3. **Category score**: Weighted average within each task type
4. **Overall SAM-Bench score**: Weighted average across all categories (0-100)

### Evaluate a model

```python
from sam_bench.evaluator import Evaluator
from sam_bench.datasets import SAMBenchDataset

dataset = SAMBenchDataset().load()
test_tasks = dataset.get_split("test")

evaluator = Evaluator()

# Evaluate a batch
predictions = [your_model(task) for task in test_tasks]
benchmark_result = evaluator.evaluate_batch(test_tasks, predictions)

print(f"Overall: {benchmark_result.overall_score:.1f}/100")
for cat, score in benchmark_result.category_scores.items():
    print(f"  {cat}: {score:.1f}")
```

## Dataset

### Splits

| Split | Size | Purpose |
|-------|------|---------|
| Test | 60% (720 tasks) | Primary evaluation |
| Validation | 20% (240 tasks) | Hyperparameter tuning |
| Train | 20% (240 tasks) | Few-shot examples |

All splits are stratified by task type and difficulty.

### Filtering

```python
# Filter by task type
recs = dataset.filter(task_type="product_recommendation")

# Filter by difficulty
hard_tasks = dataset.filter(difficulty="hard")

# Combine filters with split
test_recs = dataset.filter(split="test", task_type="product_recommendation")
```

### Data Generation

All tasks are programmatically generated with:
- **500 products** across 10 categories with realistic names, prices, ratings, and features
- **Template-based reviews** with varied sentiment (positive/mixed/negative)
- **Synthetic user profiles** with demographic variety and preference patterns
- **Price time series** with realistic patterns (stable, trending, seasonal, volatile)
- **Natural language queries** with clear intents and filters

Fully reproducible with configurable random seed (default: 42).

## Leaderboard

```python
from sam_bench.leaderboard import Leaderboard

lb = Leaderboard()
lb.submit("YourModel-7B", benchmark_result, metadata={"params": "7B"})
lb.submit("Baseline-3B", baseline_result, metadata={"params": "3B"})

# View rankings
print(lb.to_markdown())

# Compare models
comparison = lb.compare("YourModel-7B", "Baseline-3B")

# Save/load
lb.save()
```

## Project Structure

```
benchmarks/
├── sam_bench/
│   ├── __init__.py          # Package init, version, public API
│   ├── tasks.py             # Task definitions, taxonomy, generators
│   ├── evaluator.py         # Evaluation framework and metrics
│   ├── datasets.py          # Dataset interface with splits
│   └── leaderboard.py       # Scoring, ranking, results storage
├── data/
│   ├── tasks.json           # 1,200 generated benchmark tasks
│   └── metadata.json        # Dataset metadata
├── tests/
│   └── test_benchmark.py    # Unit tests
├── generate_tasks.py        # Task generation script
└── README.md
```

## Citation

```bibtex
@misc{sam-bench-2025,
  title={SAM-Bench: A Comprehensive Benchmark for Shopping Assistant Models},
  author={Project SAM Team},
  year={2025},
  url={https://github.com/snapcart-ai/sam-bench}
}
```

## License

Apache 2.0
