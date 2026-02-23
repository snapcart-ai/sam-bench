"""HuggingFace dataset interface for SAM-Bench.

Loads benchmark tasks from data/tasks.json with stratified splits
(60% test, 20% validation, 20% train) and supports filtering by
task type and difficulty.
"""

import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


_DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class SAMBenchDataset:
    """HuggingFace-compatible dataset wrapper for SAM-Bench tasks.

    Provides stratified train/validation/test splits with proportional
    representation of task types and difficulty levels in each split.
    """

    def __init__(self, data_dir: str | Path | None = None, seed: int = 42):
        """Initialize dataset.

        Args:
            data_dir: Path to directory containing tasks.json. Defaults to
                      benchmarks/data/.
            seed: Random seed for reproducible splitting.
        """
        self.data_dir = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
        self.seed = seed
        self._tasks: list[dict] = []
        self._splits: dict[str, list[dict]] = {}
        self._loaded = False

    def load(self) -> "SAMBenchDataset":
        """Load tasks from tasks.json and create splits."""
        tasks_path = self.data_dir / "tasks.json"
        if not tasks_path.exists():
            raise FileNotFoundError(
                f"tasks.json not found at {tasks_path}. "
                "Run generate_tasks.py first."
            )

        with open(tasks_path, "r") as f:
            self._tasks = json.load(f)

        self._create_splits()
        self._loaded = True
        return self

    def _create_splits(self) -> None:
        """Create stratified train/validation/test splits.

        Stratification is by (task_type, difficulty) to ensure proportional
        representation in each split.
        """
        rng = random.Random(self.seed)

        # Group tasks by (task_type, difficulty)
        strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for task in self._tasks:
            key = (task["task_type"], task["difficulty"])
            strata[key].append(task)

        train, val, test = [], [], []

        for key, group in strata.items():
            rng.shuffle(group)
            n = len(group)
            n_test = max(1, round(n * 0.6))
            n_val = max(1, round(n * 0.2))
            # Remainder goes to train
            test.extend(group[:n_test])
            val.extend(group[n_test:n_test + n_val])
            train.extend(group[n_test + n_val:])

        self._splits = {"train": train, "validation": val, "test": test}

    @property
    def tasks(self) -> list[dict]:
        """All tasks (unsplit)."""
        self._ensure_loaded()
        return self._tasks

    @property
    def splits(self) -> dict[str, list[dict]]:
        """The train/validation/test splits."""
        self._ensure_loaded()
        return self._splits

    def get_split(self, split: str) -> list[dict]:
        """Get a specific split.

        Args:
            split: One of 'train', 'validation', 'test'.

        Returns:
            List of task dicts for that split.
        """
        self._ensure_loaded()
        if split not in self._splits:
            raise ValueError(f"Unknown split '{split}'. Choose from: train, validation, test")
        return self._splits[split]

    def filter(
        self,
        split: str | None = None,
        task_type: str | None = None,
        difficulty: str | None = None,
    ) -> list[dict]:
        """Filter tasks by split, task type, and/or difficulty.

        Args:
            split: Optional split name to filter from.
            task_type: Optional task type to filter.
            difficulty: Optional difficulty to filter.

        Returns:
            Filtered list of task dicts.
        """
        self._ensure_loaded()

        if split:
            pool = self.get_split(split)
        else:
            pool = self._tasks

        results = pool
        if task_type:
            results = [t for t in results if t["task_type"] == task_type]
        if difficulty:
            results = [t for t in results if t["difficulty"] == difficulty]

        return results

    def get_feature_schema(self) -> dict[str, str]:
        """Return the feature schema for HuggingFace compatibility."""
        return {
            "task_id": "string",
            "task_type": "string",
            "difficulty": "string",
            "input_data": "dict",
            "expected_output": "dict",
            "metadata": "dict",
        }

    def summary(self) -> dict[str, Any]:
        """Return a summary of the dataset."""
        self._ensure_loaded()

        type_counts: dict[str, int] = defaultdict(int)
        diff_counts: dict[str, int] = defaultdict(int)
        for task in self._tasks:
            type_counts[task["task_type"]] += 1
            diff_counts[task["difficulty"]] += 1

        return {
            "total_tasks": len(self._tasks),
            "task_type_counts": dict(type_counts),
            "difficulty_counts": dict(diff_counts),
            "splits": {name: len(split) for name, split in self._splits.items()},
        }

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def __len__(self) -> int:
        self._ensure_loaded()
        return len(self._tasks)

    def __getitem__(self, idx: int) -> dict:
        self._ensure_loaded()
        return self._tasks[idx]

    def __repr__(self) -> str:
        if self._loaded:
            return f"SAMBenchDataset(tasks={len(self._tasks)}, splits={list(self._splits.keys())})"
        return f"SAMBenchDataset(not loaded, data_dir={self.data_dir})"
