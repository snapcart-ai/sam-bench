"""Leaderboard: scoring, ranking, and results storage for SAM-Bench.

Stores model evaluation results as JSON files and provides ranking,
comparison, and formatted output.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from sam_bench.evaluator import BenchmarkResult


@property
def _default_storage_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "leaderboard"


class LeaderboardEntry:
    """A single model's benchmark results."""

    def __init__(
        self,
        model_name: str,
        benchmark_result: BenchmarkResult,
        metadata: dict[str, Any] | None = None,
    ):
        self.model_name = model_name
        self.overall_score = benchmark_result.overall_score
        self.category_scores = benchmark_result.category_scores
        self.difficulty_scores = benchmark_result.difficulty_scores
        self.num_tasks = benchmark_result.num_tasks
        self.metadata = metadata or {}
        self.submitted_at = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "overall_score": self.overall_score,
            "category_scores": self.category_scores,
            "difficulty_scores": self.difficulty_scores,
            "num_tasks": self.num_tasks,
            "metadata": self.metadata,
            "submitted_at": self.submitted_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LeaderboardEntry":
        """Reconstruct an entry from a dict (loaded from JSON)."""
        # Build a minimal BenchmarkResult to satisfy the constructor
        br = BenchmarkResult(
            overall_score=data["overall_score"],
            category_scores=data["category_scores"],
            difficulty_scores=data["difficulty_scores"],
            num_tasks=data["num_tasks"],
            results=[],
        )
        entry = cls(data["model_name"], br, data.get("metadata"))
        entry.submitted_at = data.get("submitted_at", entry.submitted_at)
        return entry


class Leaderboard:
    """Manages model rankings and comparison for SAM-Bench."""

    def __init__(self, storage_dir: str | Path | None = None):
        """Initialize leaderboard.

        Args:
            storage_dir: Directory for storing leaderboard JSON files.
                         Defaults to benchmarks/data/leaderboard/.
        """
        if storage_dir:
            self.storage_dir = Path(storage_dir)
        else:
            self.storage_dir = Path(__file__).resolve().parent.parent / "data" / "leaderboard"
        self._entries: list[LeaderboardEntry] = []

    def submit(
        self,
        model_name: str,
        benchmark_result: BenchmarkResult,
        metadata: dict[str, Any] | None = None,
    ) -> LeaderboardEntry:
        """Submit a model's benchmark results.

        Args:
            model_name: Name/identifier of the model.
            benchmark_result: The model's BenchmarkResult.
            metadata: Optional metadata (model size, parameters, etc.).

        Returns:
            The created LeaderboardEntry.
        """
        entry = LeaderboardEntry(model_name, benchmark_result, metadata)
        self._entries.append(entry)
        return entry

    def rank(self, sort_by: str = "overall") -> list[LeaderboardEntry]:
        """Return entries ranked by score.

        Args:
            sort_by: 'overall' or a specific task type name.

        Returns:
            Entries sorted by score descending.
        """
        if sort_by == "overall":
            return sorted(self._entries, key=lambda e: e.overall_score, reverse=True)
        else:
            return sorted(
                self._entries,
                key=lambda e: e.category_scores.get(sort_by, 0),
                reverse=True,
            )

    def compare(self, model_a: str, model_b: str) -> dict[str, Any]:
        """Compare two models side-by-side.

        Args:
            model_a: Name of first model.
            model_b: Name of second model.

        Returns:
            Dict with comparison data.
        """
        entry_a = self._find(model_a)
        entry_b = self._find(model_b)

        if not entry_a:
            raise ValueError(f"Model '{model_a}' not found on leaderboard")
        if not entry_b:
            raise ValueError(f"Model '{model_b}' not found on leaderboard")

        comparison = {
            "models": [model_a, model_b],
            "overall": {
                model_a: entry_a.overall_score,
                model_b: entry_b.overall_score,
                "winner": model_a if entry_a.overall_score >= entry_b.overall_score else model_b,
            },
            "by_category": {},
            "by_difficulty": {},
        }

        all_cats = set(entry_a.category_scores) | set(entry_b.category_scores)
        for cat in sorted(all_cats):
            sa = entry_a.category_scores.get(cat, 0)
            sb = entry_b.category_scores.get(cat, 0)
            comparison["by_category"][cat] = {
                model_a: sa,
                model_b: sb,
                "winner": model_a if sa >= sb else model_b,
            }

        all_diffs = set(entry_a.difficulty_scores) | set(entry_b.difficulty_scores)
        for diff in sorted(all_diffs):
            sa = entry_a.difficulty_scores.get(diff, 0)
            sb = entry_b.difficulty_scores.get(diff, 0)
            comparison["by_difficulty"][diff] = {
                model_a: sa,
                model_b: sb,
                "winner": model_a if sa >= sb else model_b,
            }

        return comparison

    def to_markdown(self, sort_by: str = "overall") -> str:
        """Format the leaderboard as a markdown table.

        Args:
            sort_by: Ranking criterion.

        Returns:
            Markdown-formatted leaderboard string.
        """
        ranked = self.rank(sort_by)
        if not ranked:
            return "No submissions yet."

        # Header
        lines = [
            "| Rank | Model | Overall Score | Tasks |",
            "|------|-------|---------------|-------|",
        ]
        for i, entry in enumerate(ranked, 1):
            lines.append(
                f"| {i} | {entry.model_name} | {entry.overall_score:.2f} | {entry.num_tasks} |"
            )

        return "\n".join(lines)

    def save(self) -> Path:
        """Save leaderboard to JSON file.

        Returns:
            Path to the saved file.
        """
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        path = self.storage_dir / "leaderboard.json"
        data = [e.to_dict() for e in self._entries]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

    def load(self) -> "Leaderboard":
        """Load leaderboard from JSON file.

        Returns:
            Self for chaining.
        """
        path = self.storage_dir / "leaderboard.json"
        if not path.exists():
            return self
        with open(path, "r") as f:
            data = json.load(f)
        self._entries = [LeaderboardEntry.from_dict(d) for d in data]
        return self

    @property
    def entries(self) -> list[LeaderboardEntry]:
        return list(self._entries)

    def _find(self, model_name: str) -> LeaderboardEntry | None:
        for e in self._entries:
            if e.model_name == model_name:
                return e
        return None

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"Leaderboard(entries={len(self._entries)})"
