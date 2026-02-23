"""Evaluation framework and metrics for SAM-Bench.

Provides per-task scoring (NDCG, ROUGE-L, F1, accuracy) and composite
benchmark scoring with difficulty weighting.
"""

import math
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class TaskResult:
    """Result of evaluating a single task."""
    task_id: str
    task_type: str
    difficulty: str
    metrics: dict[str, float]
    score: float  # Composite task score 0-100


@dataclass
class BenchmarkResult:
    """Aggregate result of evaluating an entire benchmark run."""
    overall_score: float  # 0-100
    category_scores: dict[str, float]
    difficulty_scores: dict[str, float]
    num_tasks: int
    results: list[TaskResult]

    def to_dict(self) -> dict:
        return {
            "overall_score": self.overall_score,
            "category_scores": self.category_scores,
            "difficulty_scores": self.difficulty_scores,
            "num_tasks": self.num_tasks,
            "results": [asdict(r) for r in self.results],
        }


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------

def ndcg_at_k(predicted: list[str], expected: list[str], k: int = 5) -> float:
    """Normalized Discounted Cumulative Gain at k.

    Both predicted and expected are ordered lists of item IDs.
    Relevance is derived from position in the expected ranking.
    """
    if not expected:
        return 0.0

    # Assign relevance scores: top item = n, second = n-1, etc.
    relevance = {}
    n = len(expected)
    for i, item_id in enumerate(expected):
        relevance[item_id] = n - i

    # DCG of predicted
    dcg = 0.0
    for i, item_id in enumerate(predicted[:k]):
        rel = relevance.get(item_id, 0)
        dcg += rel / math.log2(i + 2)  # i+2 because log2(1)=0

    # Ideal DCG
    ideal_rels = sorted(relevance.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_rels):
        idcg += rel / math.log2(i + 2)

    if idcg == 0:
        return 0.0
    return dcg / idcg


def rouge_l(predicted: str, reference: str) -> float:
    """ROUGE-L score based on longest common subsequence.

    Returns F1-based ROUGE-L score between 0 and 1.
    """
    if not predicted or not reference:
        return 0.0

    pred_tokens = predicted.lower().split()
    ref_tokens = reference.lower().split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    # LCS length via dynamic programming
    m, n = len(ref_tokens), len(pred_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == pred_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs_len = dp[m][n]

    if lcs_len == 0:
        return 0.0

    precision = lcs_len / n
    recall = lcs_len / m
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def f1_score(predicted: set, expected: set) -> float:
    """F1 score for set comparison."""
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0

    tp = len(predicted & expected)
    if tp == 0:
        return 0.0

    precision = tp / len(predicted)
    recall = tp / len(expected)
    return 2 * precision * recall / (precision + recall)


def accuracy(predicted: Any, expected: Any) -> float:
    """Simple binary accuracy (1.0 if match, 0.0 otherwise)."""
    if isinstance(predicted, str) and isinstance(expected, str):
        return 1.0 if predicted.lower().strip() == expected.lower().strip() else 0.0
    return 1.0 if predicted == expected else 0.0


def precision_recall_f1(predicted: dict, expected: dict) -> dict[str, float]:
    """Precision, recall, and F1 for dict-based attribute extraction."""
    if not expected:
        return {"precision": 1.0 if not predicted else 0.0, "recall": 1.0, "f1": 1.0 if not predicted else 0.0}

    expected_keys = set(expected.keys())
    predicted_keys = set(predicted.keys()) if predicted else set()

    key_f1 = f1_score(predicted_keys, expected_keys)

    # Value-level matching for shared keys
    shared = predicted_keys & expected_keys
    if not shared:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    correct = 0
    for k in shared:
        if str(predicted.get(k, "")).lower().strip() == str(expected[k]).lower().strip():
            correct += 1
        elif isinstance(expected[k], list) and isinstance(predicted.get(k), list):
            correct += f1_score(set(predicted[k]), set(expected[k]))
        elif predicted.get(k) == expected[k]:
            correct += 1

    p = correct / len(predicted_keys) if predicted_keys else 0
    r = correct / len(expected_keys)
    f1_val = 2 * p * r / (p + r) if (p + r) > 0 else 0

    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1_val, 4)}


# ---------------------------------------------------------------------------
# Per-task-type evaluation
# ---------------------------------------------------------------------------

_DIFFICULTY_WEIGHTS = {"easy": 1.0, "medium": 1.5, "hard": 2.0}


def _evaluate_product_recommendation(prediction: dict, expected: dict) -> dict[str, float]:
    predicted_ids = prediction.get("recommended_products", [])
    expected_ids = expected.get("recommended_products", [])
    ndcg = ndcg_at_k(predicted_ids, expected_ids, k=5)
    relevance = f1_score(set(predicted_ids[:5]), set(expected_ids[:5]))
    return {"ndcg@5": round(ndcg, 4), "relevance_f1": round(relevance, 4)}


def _evaluate_product_comparison(prediction: dict, expected: dict) -> dict[str, float]:
    winner_acc = accuracy(prediction.get("winner", ""), expected.get("winner", ""))
    # Check attribute coverage in comparison
    pred_comp = prediction.get("comparison", {})
    exp_comp = expected.get("comparison", {})
    if exp_comp:
        covered = sum(1 for k in exp_comp if k in pred_comp) / len(exp_comp)
    else:
        covered = 0.0
    return {"winner_accuracy": winner_acc, "attribute_coverage": round(covered, 4)}


def _evaluate_review_synthesis(prediction: dict, expected: dict) -> dict[str, float]:
    pred_summary = prediction.get("summary", "")
    exp_summary = expected.get("summary", "")
    rouge = rouge_l(pred_summary, exp_summary)
    sentiment_acc = accuracy(
        prediction.get("overall_sentiment", ""),
        expected.get("overall_sentiment", ""),
    )
    return {"rouge_l": round(rouge, 4), "sentiment_accuracy": sentiment_acc}


def _evaluate_price_analysis(prediction: dict, expected: dict) -> dict[str, float]:
    trend_acc = accuracy(prediction.get("trend", ""), expected.get("trend", ""))
    rec_acc = accuracy(prediction.get("recommendation", ""), expected.get("recommendation", ""))
    return {"trend_accuracy": trend_acc, "recommendation_accuracy": rec_acc}


def _evaluate_purchase_decision(prediction: dict, expected: dict) -> dict[str, float]:
    decision_acc = accuracy(prediction.get("decision", ""), expected.get("decision", ""))
    budget_acc = accuracy(prediction.get("budget_fit"), expected.get("budget_fit"))
    return {"decision_accuracy": decision_acc, "budget_accuracy": budget_acc}


def _evaluate_attribute_extraction(prediction: dict, expected: dict) -> dict[str, float]:
    pred_attrs = prediction.get("attributes", {})
    exp_attrs = expected.get("attributes", {})
    prf = precision_recall_f1(pred_attrs, exp_attrs)
    return prf


def _evaluate_query_understanding(prediction: dict, expected: dict) -> dict[str, float]:
    intent_acc = accuracy(prediction.get("intent", ""), expected.get("intent", ""))
    pred_filters = prediction.get("filters", {})
    exp_filters = expected.get("filters", {})
    filter_prf = precision_recall_f1(pred_filters, exp_filters)
    return {"intent_accuracy": intent_acc, "filter_f1": filter_prf["f1"]}


def _evaluate_personalization(prediction: dict, expected: dict) -> dict[str, float]:
    predicted_ids = prediction.get("ranked_products", [])
    expected_ids = expected.get("ranked_products", [])
    ndcg = ndcg_at_k(predicted_ids, expected_ids, k=5)
    top_pick_acc = accuracy(prediction.get("top_pick", ""), expected.get("top_pick", ""))
    return {"ndcg@5": round(ndcg, 4), "top_pick_accuracy": top_pick_acc}


_EVALUATORS = {
    "product_recommendation": _evaluate_product_recommendation,
    "product_comparison": _evaluate_product_comparison,
    "review_synthesis": _evaluate_review_synthesis,
    "price_analysis": _evaluate_price_analysis,
    "purchase_decision": _evaluate_purchase_decision,
    "attribute_extraction": _evaluate_attribute_extraction,
    "query_understanding": _evaluate_query_understanding,
    "personalization": _evaluate_personalization,
}


class Evaluator:
    """Main evaluation class for SAM-Bench."""

    def evaluate(self, task: dict, prediction: dict) -> TaskResult:
        """Evaluate a single prediction against a task.

        Args:
            task: Task dict with task_type, difficulty, expected_output, etc.
            prediction: Model prediction dict (format depends on task type).

        Returns:
            TaskResult with per-metric scores and composite score.
        """
        task_type = task["task_type"]
        difficulty = task["difficulty"]
        expected = task["expected_output"]

        eval_fn = _EVALUATORS.get(task_type)
        if eval_fn is None:
            raise ValueError(f"Unknown task type: {task_type}")

        metrics = eval_fn(prediction, expected)

        # Composite: average of all metric values scaled to 0-100
        if metrics:
            raw_avg = sum(metrics.values()) / len(metrics)
        else:
            raw_avg = 0.0
        score = round(raw_avg * 100, 2)

        return TaskResult(
            task_id=task["task_id"],
            task_type=task_type,
            difficulty=difficulty,
            metrics=metrics,
            score=score,
        )

    def evaluate_batch(self, tasks: list[dict],
                       predictions: list[dict]) -> BenchmarkResult:
        """Evaluate a full set of predictions.

        Args:
            tasks: List of task dicts.
            predictions: List of prediction dicts, one per task (same order).

        Returns:
            BenchmarkResult with overall and per-category/difficulty scores.
        """
        if len(tasks) != len(predictions):
            raise ValueError(
                f"Mismatch: {len(tasks)} tasks vs {len(predictions)} predictions"
            )

        results: list[TaskResult] = []
        for task, pred in zip(tasks, predictions):
            result = self.evaluate(task, pred)
            results.append(result)

        # Aggregate by category (task type)
        cat_scores: dict[str, list[float]] = {}
        cat_weights: dict[str, list[float]] = {}
        diff_scores: dict[str, list[float]] = {}
        diff_weights: dict[str, list[float]] = {}

        for r in results:
            w = _DIFFICULTY_WEIGHTS.get(r.difficulty, 1.0)
            cat_scores.setdefault(r.task_type, []).append(r.score)
            cat_weights.setdefault(r.task_type, []).append(w)
            diff_scores.setdefault(r.difficulty, []).append(r.score)
            diff_weights.setdefault(r.difficulty, []).append(w)

        category_scores = {}
        for cat, scores in cat_scores.items():
            weights = cat_weights[cat]
            weighted = sum(s * w for s, w in zip(scores, weights))
            total_w = sum(weights)
            category_scores[cat] = round(weighted / total_w, 2) if total_w else 0.0

        difficulty_scores = {}
        for diff, scores in diff_scores.items():
            difficulty_scores[diff] = round(sum(scores) / len(scores), 2) if scores else 0.0

        # Overall: weighted average across all results
        total_weighted = sum(
            r.score * _DIFFICULTY_WEIGHTS.get(r.difficulty, 1.0)
            for r in results
        )
        total_weight = sum(
            _DIFFICULTY_WEIGHTS.get(r.difficulty, 1.0)
            for r in results
        )
        overall = round(total_weighted / total_weight, 2) if total_weight else 0.0

        return BenchmarkResult(
            overall_score=overall,
            category_scores=category_scores,
            difficulty_scores=difficulty_scores,
            num_tasks=len(results),
            results=results,
        )
