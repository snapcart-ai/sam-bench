"""Unit tests for SAM-Bench benchmark suite."""

import json
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure sam_bench is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sam_bench.tasks import (
    TASK_TYPES,
    DIFFICULTIES,
    CATEGORIES,
    TaskGenerator,
    generate_all_tasks,
    Task,
)
from sam_bench.evaluator import (
    Evaluator,
    TaskResult,
    BenchmarkResult,
    ndcg_at_k,
    rouge_l,
    f1_score,
    accuracy,
    precision_recall_f1,
)
from sam_bench.datasets import SAMBenchDataset
from sam_bench.leaderboard import Leaderboard, LeaderboardEntry


# ==========================================================================
# Task generation tests
# ==========================================================================


class TestTaskGeneration:
    """Tests for task generation correctness."""

    @pytest.fixture(scope="class")
    def tasks(self):
        return generate_all_tasks(seed=42, tasks_per_type=24)

    def test_total_count(self, tasks):
        assert len(tasks) == 24 * 8  # 24 per type, 8 types

    def test_all_task_types_present(self, tasks):
        types = {t.task_type for t in tasks}
        assert types == set(TASK_TYPES)

    def test_all_difficulties_present(self, tasks):
        diffs = {t.difficulty for t in tasks}
        assert diffs == set(DIFFICULTIES)

    def test_tasks_per_type_count(self, tasks):
        from collections import Counter
        counts = Counter(t.task_type for t in tasks)
        for tt in TASK_TYPES:
            assert counts[tt] == 24

    def test_difficulty_distribution(self, tasks):
        from collections import Counter
        counts = Counter(t.difficulty for t in tasks)
        for diff in DIFFICULTIES:
            assert counts[diff] == 64  # 8 per type * 8 types

    def test_task_has_required_fields(self, tasks):
        for task in tasks:
            assert task.task_id
            assert task.task_type in TASK_TYPES
            assert task.difficulty in DIFFICULTIES
            assert isinstance(task.input_data, dict)
            assert isinstance(task.expected_output, dict)

    def test_unique_task_ids(self, tasks):
        ids = [t.task_id for t in tasks]
        assert len(ids) == len(set(ids))

    def test_reproducibility(self):
        tasks_a = generate_all_tasks(seed=99, tasks_per_type=6)
        tasks_b = generate_all_tasks(seed=99, tasks_per_type=6)
        for a, b in zip(tasks_a, tasks_b):
            assert a.task_id == b.task_id
            assert a.task_type == b.task_type
            assert a.input_data == b.input_data

    def test_different_seeds_produce_different_tasks(self):
        tasks_a = generate_all_tasks(seed=1, tasks_per_type=6)
        tasks_b = generate_all_tasks(seed=2, tasks_per_type=6)
        # At least some tasks should differ
        diffs = sum(1 for a, b in zip(tasks_a, tasks_b) if a.input_data != b.input_data)
        assert diffs > 0

    def test_to_dict(self, tasks):
        d = tasks[0].to_dict()
        assert isinstance(d, dict)
        assert "task_id" in d
        assert "task_type" in d
        assert "input_data" in d


class TestProductRecommendation:
    def test_easy_has_small_catalog(self):
        gen = TaskGenerator(seed=42)
        gen.catalog.generate()
        task = gen._generate_product_recommendation("easy")
        assert len(task.input_data["catalog"]) <= 10
        assert "recommended_products" in task.expected_output

    def test_hard_has_multiple_categories(self):
        gen = TaskGenerator(seed=42)
        gen.catalog.generate()
        task = gen._generate_product_recommendation("hard")
        assert len(task.input_data["catalog"]) > 10


class TestProductComparison:
    def test_comparison_has_winner(self):
        gen = TaskGenerator(seed=42)
        gen.catalog.generate()
        for diff in DIFFICULTIES:
            task = gen._generate_product_comparison(diff)
            assert task.expected_output["winner"]
            assert task.expected_output["comparison"]


class TestReviewSynthesis:
    def test_review_count_by_difficulty(self):
        gen = TaskGenerator(seed=42)
        gen.catalog.generate()
        easy = gen._generate_review_synthesis("easy")
        hard = gen._generate_review_synthesis("hard")
        assert len(easy.input_data["reviews"]) < len(hard.input_data["reviews"])


class TestPriceAnalysis:
    def test_has_price_history(self):
        gen = TaskGenerator(seed=42)
        gen.catalog.generate()
        task = gen._generate_price_analysis("medium")
        assert len(task.input_data["price_history"]) > 0
        assert task.expected_output["recommendation"] in ("buy_now", "wait")


# ==========================================================================
# Evaluator metric tests
# ==========================================================================


class TestMetrics:
    def test_ndcg_perfect(self):
        expected = ["a", "b", "c", "d", "e"]
        predicted = ["a", "b", "c", "d", "e"]
        assert ndcg_at_k(predicted, expected, k=5) == pytest.approx(1.0)

    def test_ndcg_reversed(self):
        expected = ["a", "b", "c"]
        predicted = ["c", "b", "a"]
        score = ndcg_at_k(predicted, expected, k=3)
        assert 0 < score < 1

    def test_ndcg_empty(self):
        assert ndcg_at_k([], ["a", "b"], k=5) == 0.0
        assert ndcg_at_k(["a"], [], k=5) == 0.0

    def test_rouge_l_identical(self):
        text = "this is a test sentence"
        assert rouge_l(text, text) == pytest.approx(1.0)

    def test_rouge_l_partial(self):
        pred = "this is a test"
        ref = "this is a different test sentence"
        score = rouge_l(pred, ref)
        assert 0 < score < 1

    def test_rouge_l_empty(self):
        assert rouge_l("", "hello") == 0.0
        assert rouge_l("hello", "") == 0.0

    def test_f1_perfect(self):
        assert f1_score({"a", "b"}, {"a", "b"}) == pytest.approx(1.0)

    def test_f1_partial(self):
        score = f1_score({"a", "b", "c"}, {"a", "b", "d"})
        assert 0 < score < 1

    def test_f1_no_overlap(self):
        assert f1_score({"a"}, {"b"}) == 0.0

    def test_f1_empty_both(self):
        assert f1_score(set(), set()) == 1.0

    def test_accuracy_match(self):
        assert accuracy("buy_now", "buy_now") == 1.0
        assert accuracy("Buy_Now", "buy_now") == 1.0  # case-insensitive for str

    def test_accuracy_mismatch(self):
        assert accuracy("buy_now", "wait") == 0.0

    def test_precision_recall_f1_exact(self):
        pred = {"brand": "Nike", "category": "Shoes"}
        exp = {"brand": "Nike", "category": "Shoes"}
        result = precision_recall_f1(pred, exp)
        assert result["f1"] == pytest.approx(1.0)

    def test_precision_recall_f1_partial(self):
        pred = {"brand": "Nike", "color": "Red"}
        exp = {"brand": "Nike", "category": "Shoes"}
        result = precision_recall_f1(pred, exp)
        assert 0 < result["f1"] < 1


class TestEvaluator:
    def test_evaluate_single_task(self):
        task = {
            "task_id": "test_001",
            "task_type": "price_analysis",
            "difficulty": "easy",
            "expected_output": {
                "trend": "stable",
                "recommendation": "wait",
            },
        }
        prediction = {"trend": "stable", "recommendation": "wait"}
        ev = Evaluator()
        result = ev.evaluate(task, prediction)
        assert isinstance(result, TaskResult)
        assert result.score == 100.0

    def test_evaluate_wrong_prediction(self):
        task = {
            "task_id": "test_002",
            "task_type": "price_analysis",
            "difficulty": "easy",
            "expected_output": {
                "trend": "stable",
                "recommendation": "wait",
            },
        }
        prediction = {"trend": "volatile", "recommendation": "buy_now"}
        ev = Evaluator()
        result = ev.evaluate(task, prediction)
        assert result.score == 0.0

    def test_evaluate_batch(self):
        tasks = [
            {
                "task_id": f"test_{i:03d}",
                "task_type": "price_analysis",
                "difficulty": diff,
                "expected_output": {"trend": "stable", "recommendation": "wait"},
            }
            for i, diff in enumerate(["easy", "medium", "hard"])
        ]
        predictions = [
            {"trend": "stable", "recommendation": "wait"},
            {"trend": "stable", "recommendation": "wait"},
            {"trend": "stable", "recommendation": "wait"},
        ]
        ev = Evaluator()
        result = ev.evaluate_batch(tasks, predictions)
        assert isinstance(result, BenchmarkResult)
        assert result.overall_score == 100.0
        assert result.num_tasks == 3
        assert "easy" in result.difficulty_scores

    def test_evaluate_batch_mismatch_raises(self):
        ev = Evaluator()
        with pytest.raises(ValueError, match="Mismatch"):
            ev.evaluate_batch([{"task_id": "a", "task_type": "price_analysis",
                                "difficulty": "easy",
                                "expected_output": {}}], [])

    def test_unknown_task_type_raises(self):
        ev = Evaluator()
        with pytest.raises(ValueError, match="Unknown task type"):
            ev.evaluate(
                {"task_id": "x", "task_type": "fake_type", "difficulty": "easy",
                 "expected_output": {}},
                {},
            )

    def test_score_range(self):
        """Scores should be between 0 and 100."""
        gen = TaskGenerator(seed=42)
        tasks = gen.generate_all(tasks_per_type=6)
        ev = Evaluator()
        for task in tasks:
            # Use the expected output as a "perfect" prediction
            result = ev.evaluate(task.to_dict(), task.expected_output)
            assert 0 <= result.score <= 100, f"Score {result.score} out of range for {task.task_id}"


# ==========================================================================
# Dataset tests
# ==========================================================================


class TestDataset:
    @pytest.fixture(scope="class")
    def dataset(self):
        data_dir = Path(__file__).resolve().parent.parent / "data"
        ds = SAMBenchDataset(data_dir=data_dir)
        ds.load()
        return ds

    def test_load_count(self, dataset):
        assert len(dataset) == 1200

    def test_splits_exist(self, dataset):
        assert set(dataset.splits.keys()) == {"train", "validation", "test"}

    def test_splits_cover_all_tasks(self, dataset):
        total = sum(len(s) for s in dataset.splits.values())
        assert total == len(dataset)

    def test_test_split_largest(self, dataset):
        assert len(dataset.get_split("test")) > len(dataset.get_split("train"))
        assert len(dataset.get_split("test")) > len(dataset.get_split("validation"))

    def test_filter_by_type(self, dataset):
        recs = dataset.filter(task_type="product_recommendation")
        assert all(t["task_type"] == "product_recommendation" for t in recs)
        assert len(recs) == 150

    def test_filter_by_difficulty(self, dataset):
        easy = dataset.filter(difficulty="easy")
        assert all(t["difficulty"] == "easy" for t in easy)
        assert len(easy) == 400

    def test_filter_by_split_and_type(self, dataset):
        test_recs = dataset.filter(split="test", task_type="product_recommendation")
        assert all(t["task_type"] == "product_recommendation" for t in test_recs)
        assert len(test_recs) > 0

    def test_stratification(self, dataset):
        """Each split should have all task types and difficulties."""
        for split_name in ["train", "validation", "test"]:
            split = dataset.get_split(split_name)
            types = {t["task_type"] for t in split}
            diffs = {t["difficulty"] for t in split}
            assert types == set(TASK_TYPES), f"{split_name} missing task types"
            assert diffs == set(DIFFICULTIES), f"{split_name} missing difficulties"

    def test_feature_schema(self, dataset):
        schema = dataset.get_feature_schema()
        assert "task_id" in schema
        assert "task_type" in schema

    def test_summary(self, dataset):
        s = dataset.summary()
        assert s["total_tasks"] == 1200
        assert "splits" in s

    def test_invalid_split_raises(self, dataset):
        with pytest.raises(ValueError, match="Unknown split"):
            dataset.get_split("nonexistent")

    def test_getitem(self, dataset):
        task = dataset[0]
        assert "task_id" in task

    def test_file_not_found(self):
        ds = SAMBenchDataset(data_dir="/nonexistent/path")
        with pytest.raises(FileNotFoundError):
            ds.load()


# ==========================================================================
# Leaderboard tests
# ==========================================================================


class TestLeaderboard:
    def _make_result(self, score: float) -> BenchmarkResult:
        return BenchmarkResult(
            overall_score=score,
            category_scores={"product_recommendation": score, "price_analysis": score - 5},
            difficulty_scores={"easy": score + 5, "hard": score - 10},
            num_tasks=100,
            results=[],
        )

    def test_submit_and_rank(self):
        lb = Leaderboard()
        lb.submit("ModelA", self._make_result(85.0))
        lb.submit("ModelB", self._make_result(92.0))
        lb.submit("ModelC", self._make_result(78.0))

        ranked = lb.rank()
        assert ranked[0].model_name == "ModelB"
        assert ranked[1].model_name == "ModelA"
        assert ranked[2].model_name == "ModelC"

    def test_rank_by_category(self):
        lb = Leaderboard()
        lb.submit("ModelA", self._make_result(85.0))
        lb.submit("ModelB", self._make_result(92.0))

        ranked = lb.rank(sort_by="product_recommendation")
        assert ranked[0].model_name == "ModelB"

    def test_compare(self):
        lb = Leaderboard()
        lb.submit("ModelA", self._make_result(85.0))
        lb.submit("ModelB", self._make_result(92.0))

        comp = lb.compare("ModelA", "ModelB")
        assert comp["overall"]["winner"] == "ModelB"
        assert comp["models"] == ["ModelA", "ModelB"]

    def test_compare_unknown_raises(self):
        lb = Leaderboard()
        lb.submit("ModelA", self._make_result(85.0))
        with pytest.raises(ValueError, match="not found"):
            lb.compare("ModelA", "Unknown")

    def test_to_markdown(self):
        lb = Leaderboard()
        lb.submit("ModelA", self._make_result(85.0))
        lb.submit("ModelB", self._make_result(92.0))
        md = lb.to_markdown()
        assert "ModelA" in md
        assert "ModelB" in md
        assert "| Rank |" in md

    def test_to_markdown_empty(self):
        lb = Leaderboard()
        assert lb.to_markdown() == "No submissions yet."

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lb = Leaderboard(storage_dir=tmpdir)
            lb.submit("ModelA", self._make_result(85.0))
            lb.submit("ModelB", self._make_result(92.0))
            lb.save()

            lb2 = Leaderboard(storage_dir=tmpdir)
            lb2.load()
            assert len(lb2) == 2
            ranked = lb2.rank()
            assert ranked[0].model_name == "ModelB"

    def test_len(self):
        lb = Leaderboard()
        assert len(lb) == 0
        lb.submit("ModelA", self._make_result(85.0))
        assert len(lb) == 1
