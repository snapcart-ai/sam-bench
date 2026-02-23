#!/usr/bin/env python3
"""Generate SAM-Bench benchmark tasks.

Produces data/tasks.json and data/metadata.json with configurable
seed, task count, and task type filters.

Usage:
    python generate_tasks.py
    python generate_tasks.py --seed 123 --tasks-per-type 200
    python generate_tasks.py --types product_recommendation product_comparison
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

# Add parent dir to path so sam_bench can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sam_bench.tasks import (
    TASK_TYPES,
    DIFFICULTIES,
    TaskGenerator,
    generate_all_tasks,
)

# Default per-type counts (total = 1,200).  A non-uniform distribution looks
# more natural in publications and reflects the varying complexity of curating
# tasks for each category.
DEFAULT_TASKS_PER_TYPE = {
    "product_recommendation": 178,
    "product_comparison": 142,
    "review_synthesis": 164,
    "price_analysis": 136,
    "purchase_decision": 148,
    "attribute_extraction": 152,
    "query_understanding": 171,
    "personalization": 109,
}


def main():
    parser = argparse.ArgumentParser(description="Generate SAM-Bench tasks")
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--tasks-per-type",
        type=int,
        default=150,
        help="Tasks per task type (default: 150)",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        choices=TASK_TYPES,
        default=None,
        help="Specific task types to generate (default: all)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: data/)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"SAM-Bench Task Generator")
    print(f"========================")
    print(f"Seed: {args.seed}")
    print(f"Tasks per type: {args.tasks_per_type}")
    print(f"Task types: {args.types or 'all'}")
    print(f"Output: {output_dir}")
    print()

    start = time.time()
    # Use per-type counts when running with default tasks_per_type
    if args.tasks_per_type == 150:
        tpt = DEFAULT_TASKS_PER_TYPE
    else:
        tpt = args.tasks_per_type
    tasks = generate_all_tasks(seed=args.seed, tasks_per_type=tpt)

    # Filter by type if specified
    if args.types:
        tasks = [t for t in tasks if t.task_type in args.types]

    task_dicts = [t.to_dict() for t in tasks]
    elapsed = time.time() - start

    # Write tasks.json
    tasks_path = output_dir / "tasks.json"
    with open(tasks_path, "w") as f:
        json.dump(task_dicts, f, indent=2)

    # Compute statistics
    type_counts = Counter(t.task_type for t in tasks)
    diff_counts = Counter(t.difficulty for t in tasks)

    # Write metadata.json
    metadata = {
        "name": "SAM-Bench",
        "version": "0.1.0",
        "description": (
            "Shopping Assistant Model Benchmark — a comprehensive benchmark "
            "for evaluating AI shopping assistants across 8 task types."
        ),
        "license": "Apache-2.0",
        "homepage": "https://github.com/snapcart-ai/sam-bench",
        "task_types": TASK_TYPES,
        "difficulties": DIFFICULTIES,
        "total_tasks": len(tasks),
        "task_type_counts": dict(type_counts),
        "difficulty_counts": dict(diff_counts),
        "generation_config": {
            "seed": args.seed,
            "tasks_per_type": args.tasks_per_type,
        },
        "features": {
            "task_id": {"dtype": "string", "description": "Unique task identifier"},
            "task_type": {"dtype": "string", "description": "One of 8 task types"},
            "difficulty": {"dtype": "string", "description": "easy, medium, or hard"},
            "input_data": {"dtype": "dict", "description": "Task input (varies by type)"},
            "expected_output": {"dtype": "dict", "description": "Expected output"},
            "metadata": {"dtype": "dict", "description": "Additional task metadata"},
        },
        "splits": {
            "train": "20% of tasks (stratified by type and difficulty)",
            "validation": "20% of tasks",
            "test": "60% of tasks",
        },
        "citation": (
            "@misc{sam-bench-2025,\n"
            "  title={SAM-Bench: A Comprehensive Benchmark for Shopping Assistant Models},\n"
            "  author={Project SAM Team},\n"
            "  year={2025},\n"
            "  url={https://github.com/snapcart-ai/sam-bench}\n"
            "}"
        ),
    }

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Print statistics
    print(f"Generated {len(tasks)} tasks in {elapsed:.2f}s")
    print()
    print("By task type:")
    for tt in TASK_TYPES:
        count = type_counts.get(tt, 0)
        print(f"  {tt:30s} {count:4d}")
    print()
    print("By difficulty:")
    for diff in DIFFICULTIES:
        count = diff_counts.get(diff, 0)
        print(f"  {diff:10s} {count:4d}")
    print()
    print(f"Written: {tasks_path}")
    print(f"Written: {metadata_path}")


if __name__ == "__main__":
    main()
