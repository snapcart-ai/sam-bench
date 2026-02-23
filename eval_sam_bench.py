#!/usr/bin/env python3
"""SAM-Bench Evaluation CLI Runner.

Run any model against the SAM-Bench benchmark and get scored results.

Usage:
    python eval_sam_bench.py --backend baseline --model heuristic
    python eval_sam_bench.py --backend api --model gpt-4o-mini --api-key $KEY
    python eval_sam_bench.py --backend huggingface --model ./models/sam-1-base
"""

import argparse
import sys
from pathlib import Path

# Ensure both evaluation/ and benchmarks/ packages are importable
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "benchmarks"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a model on SAM-Bench.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python eval_sam_bench.py --backend baseline --model random\n"
            "  python eval_sam_bench.py --backend baseline --model heuristic\n"
            "  python eval_sam_bench.py --backend api --model gpt-4o-mini\n"
            "  python eval_sam_bench.py --backend huggingface --model meta-llama/Llama-2-7b-hf\n"
        ),
    )

    # Required
    parser.add_argument(
        "--backend", required=True,
        choices=["baseline", "huggingface", "api"],
        help="Model backend to use.",
    )
    parser.add_argument(
        "--model", required=True,
        help="Model name/path (baseline: 'random'/'heuristic', api: model name, hf: model path).",
    )

    # Dataset filtering
    parser.add_argument("--split", default="test", help="Dataset split (default: test).")
    parser.add_argument(
        "--task-types", nargs="+", default=None,
        help="Filter to specific task types (e.g., price_analysis personalization).",
    )
    parser.add_argument(
        "--difficulties", nargs="+", default=None,
        help="Filter to specific difficulties (e.g., easy medium).",
    )
    parser.add_argument(
        "--max-tasks", type=int, default=None,
        help="Maximum number of tasks to evaluate.",
    )

    # Output
    parser.add_argument("--output-dir", default=None, help="Directory to save results JSON.")
    parser.add_argument("--submit-leaderboard", action="store_true", help="Submit results to leaderboard.")

    # API adapter options
    parser.add_argument("--api-base", default=None, help="API base URL (default: env OPENAI_API_BASE).")
    parser.add_argument("--api-key", default=None, help="API key (default: env OPENAI_API_KEY).")

    # HuggingFace adapter options
    parser.add_argument("--device", default="auto", help="Device for HF model (default: auto).")
    parser.add_argument("--dtype", default="auto", help="Dtype for HF model (default: auto).")

    # Generation
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from tqdm import tqdm
    from sam_bench import SAMBenchDataset, Evaluator, Leaderboard
    from evaluation.adapters import get_adapter
    from evaluation.reporting.reporter import ResultsReporter

    # --- Load dataset ---
    print(f"Loading SAM-Bench dataset...")
    dataset = SAMBenchDataset().load()
    tasks = dataset.get_split(args.split)
    print(f"  Split '{args.split}': {len(tasks)} tasks")

    # --- Apply filters ---
    if args.task_types:
        tasks = [t for t in tasks if t["task_type"] in args.task_types]
        print(f"  Filtered to task types {args.task_types}: {len(tasks)} tasks")
    if args.difficulties:
        tasks = [t for t in tasks if t["difficulty"] in args.difficulties]
        print(f"  Filtered to difficulties {args.difficulties}: {len(tasks)} tasks")
    if args.max_tasks and len(tasks) > args.max_tasks:
        tasks = tasks[:args.max_tasks]
        print(f"  Limited to {args.max_tasks} tasks")

    if not tasks:
        print("No tasks to evaluate. Check your filters.")
        sys.exit(1)

    # --- Create adapter ---
    adapter_kwargs = {"model": args.model, "seed": args.seed}
    if args.backend == "api":
        if args.api_base:
            adapter_kwargs["api_base"] = args.api_base
        if args.api_key:
            adapter_kwargs["api_key"] = args.api_key
        adapter_kwargs["temperature"] = args.temperature
    elif args.backend == "huggingface":
        adapter_kwargs["device"] = args.device
        adapter_kwargs["dtype"] = args.dtype
        adapter_kwargs["temperature"] = args.temperature

    adapter = get_adapter(args.backend, **adapter_kwargs)
    print(f"\nAdapter: {args.backend} ({args.model})")

    # --- Setup ---
    adapter.setup()

    # --- Run inference ---
    print(f"\nRunning inference on {len(tasks)} tasks...")
    predictions = []
    for task in tqdm(tasks, desc="Evaluating"):
        pred = adapter.predict(task)
        predictions.append(pred)

    # --- Teardown ---
    adapter.teardown()

    # --- Evaluate ---
    print("\nScoring predictions...")
    evaluator = Evaluator()
    benchmark_result = evaluator.evaluate_batch(tasks, predictions)

    # --- Report ---
    run_config = {
        "backend": args.backend,
        "model": args.model,
        "split": args.split,
        "num_tasks": len(tasks),
        "temperature": args.temperature,
        "seed": args.seed,
    }
    reporter = ResultsReporter(benchmark_result, run_config)
    reporter.print_summary()

    # --- Save results ---
    if args.output_dir:
        reporter.save_results(args.output_dir)

    # --- Leaderboard ---
    if args.submit_leaderboard:
        print("Submitting to leaderboard...")
        leaderboard = Leaderboard()
        leaderboard.load()
        model_label = f"{args.backend}/{args.model}"
        leaderboard.submit(model_label, benchmark_result, metadata=run_config)
        saved_path = leaderboard.save()
        print(f"Leaderboard updated: {saved_path}")
        print("\n" + leaderboard.to_markdown())


if __name__ == "__main__":
    main()
