"""Results reporting for SAM-Bench evaluation runs.

Provides formatted console output and JSON file saving.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class ResultsReporter:
    """Reports SAM-Bench evaluation results to console and files.

    Args:
        benchmark_result: A BenchmarkResult from the evaluator.
        run_config: Dict of run configuration (model, backend, etc.).
    """

    def __init__(self, benchmark_result: Any, run_config: dict | None = None):
        self.result = benchmark_result
        self.config = run_config or {}

    def print_summary(self) -> None:
        """Print a formatted summary to the console."""
        print("\n" + "=" * 60)
        print("  SAM-Bench Evaluation Results")
        print("=" * 60)

        if self.config:
            print(f"\n  Backend:  {self.config.get('backend', 'N/A')}")
            print(f"  Model:    {self.config.get('model', 'N/A')}")
            print(f"  Tasks:    {self.result.num_tasks}")

        print(f"\n  Overall Score: {self.result.overall_score:.2f} / 100")

        # Category scores with bar chart
        if self.result.category_scores:
            print("\n  Scores by Task Type:")
            print("  " + "-" * 50)
            max_name_len = max(len(k) for k in self.result.category_scores)
            for cat, score in sorted(self.result.category_scores.items()):
                bar_len = int(score / 100 * 30)
                bar = "#" * bar_len + "." * (30 - bar_len)
                print(f"  {cat:<{max_name_len}}  [{bar}] {score:6.2f}")

        # Difficulty scores
        if self.result.difficulty_scores:
            print("\n  Scores by Difficulty:")
            print("  " + "-" * 50)
            for diff in ["easy", "medium", "hard"]:
                score = self.result.difficulty_scores.get(diff, 0)
                bar_len = int(score / 100 * 30)
                bar = "#" * bar_len + "." * (30 - bar_len)
                print(f"  {diff:<8}  [{bar}] {score:6.2f}")

        print("\n" + "=" * 60 + "\n")

    def save_results(self, output_dir: str | Path) -> Path:
        """Save detailed results to a JSON file.

        Args:
            output_dir: Directory to save results in.

        Returns:
            Path to the saved JSON file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = self.config.get("model", "unknown").replace("/", "_")
        filename = f"sam_bench_{model_name}_{timestamp}.json"
        filepath = output_dir / filename

        data = {
            "timestamp": datetime.now().isoformat(),
            "config": self.config,
            "overall_score": self.result.overall_score,
            "category_scores": self.result.category_scores,
            "difficulty_scores": self.result.difficulty_scores,
            "num_tasks": self.result.num_tasks,
            "results": [
                {
                    "task_id": r.task_id,
                    "task_type": r.task_type,
                    "difficulty": r.difficulty,
                    "metrics": r.metrics,
                    "score": r.score,
                }
                for r in self.result.results
            ],
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        print(f"Results saved to: {filepath}")
        return filepath
