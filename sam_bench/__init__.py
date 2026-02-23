"""SAM-Bench: Shopping Assistant Model Benchmark.

A comprehensive benchmark for evaluating AI shopping assistants across
8 task types covering product recommendation, comparison, review synthesis,
price analysis, purchase decisions, attribute extraction, query understanding,
and personalization.
"""

__version__ = "0.1.0"

from sam_bench.tasks import (
    TASK_TYPES,
    DIFFICULTIES,
    TaskGenerator,
    generate_all_tasks,
)
from sam_bench.evaluator import Evaluator, TaskResult, BenchmarkResult
from sam_bench.datasets import SAMBenchDataset
from sam_bench.leaderboard import Leaderboard

__all__ = [
    "TASK_TYPES",
    "DIFFICULTIES",
    "TaskGenerator",
    "generate_all_tasks",
    "Evaluator",
    "TaskResult",
    "BenchmarkResult",
    "SAMBenchDataset",
    "Leaderboard",
]
