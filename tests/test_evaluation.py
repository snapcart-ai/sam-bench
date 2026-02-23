"""Unit tests for the SAM-Bench evaluation infrastructure."""

import json
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure packages are importable
_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "benchmarks"))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_tasks():
    """Load a small sample of tasks from the dataset."""
    from sam_bench import SAMBenchDataset
    dataset = SAMBenchDataset().load()
    # Get 2 tasks per type for a quick representative sample
    tasks = []
    for task_type in [
        "product_recommendation", "product_comparison", "review_synthesis",
        "price_analysis", "purchase_decision", "attribute_extraction",
        "query_understanding", "personalization",
    ]:
        filtered = dataset.filter(task_type=task_type)[:2]
        tasks.extend(filtered)
    return tasks


@pytest.fixture
def sample_task_by_type(sample_tasks):
    """Return a dict mapping task_type -> first task of that type."""
    by_type = {}
    for t in sample_tasks:
        if t["task_type"] not in by_type:
            by_type[t["task_type"]] = t
    return by_type


# ---------------------------------------------------------------------------
# Prompt tests
# ---------------------------------------------------------------------------

class TestPrompts:
    """Test that prompts are correctly built for all 8 task types."""

    def test_build_prompt_all_types(self, sample_task_by_type):
        from evaluation.prompts.templates import build_prompt

        for task_type, task in sample_task_by_type.items():
            prompt = build_prompt(task_type, task["input_data"])
            assert isinstance(prompt, str)
            assert len(prompt) > 100, f"Prompt for {task_type} too short"

    def test_prompt_contains_expected_keys(self, sample_task_by_type):
        from evaluation.prompts.templates import build_prompt

        # Check that prompts mention the key field names the evaluator expects
        expected_keys = {
            "product_recommendation": "recommended_products",
            "product_comparison": "winner",
            "review_synthesis": "overall_sentiment",
            "price_analysis": "trend",
            "purchase_decision": "decision",
            "attribute_extraction": "attributes",
            "query_understanding": "intent",
            "personalization": "ranked_products",
        }
        for task_type, task in sample_task_by_type.items():
            prompt = build_prompt(task_type, task["input_data"])
            key = expected_keys[task_type]
            assert key in prompt, f"Prompt for {task_type} missing key '{key}'"

    def test_build_prompt_unknown_type(self):
        from evaluation.prompts.templates import build_prompt
        with pytest.raises(ValueError, match="Unknown task type"):
            build_prompt("nonexistent_type", {})


# ---------------------------------------------------------------------------
# Parser tests
# ---------------------------------------------------------------------------

class TestParser:
    """Test output parsing strategies."""

    def test_parse_clean_json(self):
        from evaluation.parsing.output_parser import parse_prediction
        raw = '{"trend": "stable", "recommendation": "wait"}'
        result = parse_prediction("price_analysis", raw)
        assert result["trend"] == "stable"
        assert result["recommendation"] == "wait"

    def test_parse_code_fenced_json(self):
        from evaluation.parsing.output_parser import parse_prediction
        raw = 'Here is my analysis:\n```json\n{"trend": "trending_up", "recommendation": "buy_now"}\n```'
        result = parse_prediction("price_analysis", raw)
        assert result["trend"] == "trending_up"

    def test_parse_brace_wrapped_json(self):
        from evaluation.parsing.output_parser import parse_prediction
        raw = 'The analysis shows: {"trend": "seasonal", "recommendation": "buy_now"} based on data.'
        result = parse_prediction("price_analysis", raw)
        assert result["trend"] == "seasonal"

    def test_parse_trailing_comma_fixup(self):
        from evaluation.parsing.output_parser import parse_prediction
        raw = '{"trend": "stable", "recommendation": "wait",}'
        result = parse_prediction("price_analysis", raw)
        assert result["trend"] == "stable"

    def test_parse_fallback_price_analysis(self):
        from evaluation.parsing.output_parser import parse_prediction
        raw = "The price trend is trending_down and I recommend you buy_now."
        result = parse_prediction("price_analysis", raw)
        assert result.get("trend") == "trending_down"
        assert result.get("recommendation") == "buy_now"

    def test_parse_fallback_product_recommendation(self):
        from evaluation.parsing.output_parser import parse_prediction
        raw = "I recommend prod_electronics_001 and prod_electronics_005."
        result = parse_prediction("product_recommendation", raw)
        assert "prod_electronics_001" in result.get("recommended_products", [])

    def test_parse_empty_returns_empty_dict(self):
        from evaluation.parsing.output_parser import parse_prediction
        assert parse_prediction("price_analysis", "") == {}
        assert parse_prediction("price_analysis", "   ") == {}

    def test_parse_gibberish_returns_empty_dict(self):
        from evaluation.parsing.output_parser import parse_prediction
        assert parse_prediction("price_analysis", "asdfghjkl qwerty") == {}


# ---------------------------------------------------------------------------
# Baseline tests
# ---------------------------------------------------------------------------

class TestBaseline:
    """Test that baseline adapters produce valid output shapes."""

    def test_random_baseline_all_types(self, sample_task_by_type):
        from evaluation.adapters.baseline import BaselineAdapter
        adapter = BaselineAdapter(model="random", seed=42)

        for task_type, task in sample_task_by_type.items():
            pred = adapter.predict(task)
            assert isinstance(pred, dict), f"Random baseline returned non-dict for {task_type}"
            assert len(pred) > 0, f"Random baseline returned empty dict for {task_type}"

    def test_heuristic_baseline_all_types(self, sample_task_by_type):
        from evaluation.adapters.baseline import BaselineAdapter
        adapter = BaselineAdapter(model="heuristic", seed=42)

        for task_type, task in sample_task_by_type.items():
            pred = adapter.predict(task)
            assert isinstance(pred, dict), f"Heuristic baseline returned non-dict for {task_type}"
            assert len(pred) > 0, f"Heuristic baseline returned empty dict for {task_type}"

    def test_random_recommendation_shape(self, sample_task_by_type):
        from evaluation.adapters.baseline import BaselineAdapter
        adapter = BaselineAdapter(model="random", seed=42)
        task = sample_task_by_type["product_recommendation"]
        pred = adapter.predict(task)
        assert "recommended_products" in pred
        assert isinstance(pred["recommended_products"], list)
        assert len(pred["recommended_products"]) <= 5

    def test_heuristic_price_analysis_shape(self, sample_task_by_type):
        from evaluation.adapters.baseline import BaselineAdapter
        adapter = BaselineAdapter(model="heuristic", seed=42)
        task = sample_task_by_type["price_analysis"]
        pred = adapter.predict(task)
        assert pred.get("trend") in ["stable", "trending_down", "trending_up", "seasonal", "volatile"]
        assert pred.get("recommendation") in ["buy_now", "wait"]

    def test_invalid_strategy_raises(self):
        from evaluation.adapters.baseline import BaselineAdapter
        with pytest.raises(ValueError, match="Unknown baseline strategy"):
            BaselineAdapter(model="invalid_strategy")


# ---------------------------------------------------------------------------
# End-to-end tests
# ---------------------------------------------------------------------------

class TestEndToEnd:
    """Test baseline → evaluate → check scores pipeline."""

    def test_heuristic_beats_random(self, sample_tasks):
        from evaluation.adapters.baseline import BaselineAdapter
        from sam_bench import Evaluator

        evaluator = Evaluator()

        # Random baseline
        random_adapter = BaselineAdapter(model="random", seed=42)
        random_preds = [random_adapter.predict(t) for t in sample_tasks]
        random_result = evaluator.evaluate_batch(sample_tasks, random_preds)

        # Heuristic baseline
        heuristic_adapter = BaselineAdapter(model="heuristic", seed=42)
        heuristic_preds = [heuristic_adapter.predict(t) for t in sample_tasks]
        heuristic_result = evaluator.evaluate_batch(sample_tasks, heuristic_preds)

        assert heuristic_result.overall_score > random_result.overall_score, (
            f"Heuristic ({heuristic_result.overall_score:.2f}) should beat "
            f"random ({random_result.overall_score:.2f})"
        )

    def test_scores_in_valid_range(self, sample_tasks):
        from evaluation.adapters.baseline import BaselineAdapter
        from sam_bench import Evaluator

        adapter = BaselineAdapter(model="heuristic", seed=42)
        preds = [adapter.predict(t) for t in sample_tasks]
        evaluator = Evaluator()
        result = evaluator.evaluate_batch(sample_tasks, preds)

        assert 0 <= result.overall_score <= 100
        for r in result.results:
            assert 0 <= r.score <= 100


# ---------------------------------------------------------------------------
# Reporter tests
# ---------------------------------------------------------------------------

class TestReporter:
    """Test results reporting."""

    def test_print_summary(self, sample_tasks, capsys):
        from evaluation.adapters.baseline import BaselineAdapter
        from sam_bench import Evaluator
        from evaluation.reporting.reporter import ResultsReporter

        adapter = BaselineAdapter(model="heuristic", seed=42)
        preds = [adapter.predict(t) for t in sample_tasks]
        evaluator = Evaluator()
        result = evaluator.evaluate_batch(sample_tasks, preds)

        reporter = ResultsReporter(result, {"backend": "baseline", "model": "heuristic"})
        reporter.print_summary()

        captured = capsys.readouterr()
        assert "SAM-Bench Evaluation Results" in captured.out
        assert "Overall Score" in captured.out

    def test_save_results_json(self, sample_tasks):
        from evaluation.adapters.baseline import BaselineAdapter
        from sam_bench import Evaluator
        from evaluation.reporting.reporter import ResultsReporter

        adapter = BaselineAdapter(model="heuristic", seed=42)
        preds = [adapter.predict(t) for t in sample_tasks]
        evaluator = Evaluator()
        result = evaluator.evaluate_batch(sample_tasks, preds)

        reporter = ResultsReporter(result, {"backend": "baseline", "model": "heuristic"})

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = reporter.save_results(tmpdir)
            assert filepath.exists()
            with open(filepath) as f:
                data = json.load(f)
            assert "overall_score" in data
            assert "results" in data
            assert len(data["results"]) == len(sample_tasks)


# ---------------------------------------------------------------------------
# Adapter registry tests
# ---------------------------------------------------------------------------

class TestAdapterRegistry:
    """Test the adapter registry."""

    def test_get_baseline_adapter(self):
        from evaluation.adapters import get_adapter, BaselineAdapter
        adapter = get_adapter("baseline", model="random")
        assert isinstance(adapter, BaselineAdapter)

    def test_get_api_adapter(self):
        from evaluation.adapters import get_adapter, APIAdapter
        adapter = get_adapter("api", model="gpt-4o-mini")
        assert isinstance(adapter, APIAdapter)

    def test_get_huggingface_adapter(self):
        from evaluation.adapters import get_adapter, HuggingFaceAdapter
        adapter = get_adapter("huggingface", model="some-model")
        assert isinstance(adapter, HuggingFaceAdapter)

    def test_unknown_backend_raises(self):
        from evaluation.adapters import get_adapter
        with pytest.raises(ValueError, match="Unknown backend"):
            get_adapter("nonexistent")


# ---------------------------------------------------------------------------
# Formatting tests
# ---------------------------------------------------------------------------

class TestFormatting:
    """Test input data formatting functions."""

    def test_format_product_compact(self):
        from evaluation.prompts.formatting import format_product
        product = {
            "product_id": "prod_001",
            "name": "Test Product",
            "price": 29.99,
            "rating": 4.5,
            "num_reviews": 100,
            "features": ["Feature A", "Feature B"],
        }
        result = format_product(product, compact=True)
        assert "prod_001" in result
        assert "$29.99" in result

    def test_format_product_detailed(self):
        from evaluation.prompts.formatting import format_product
        product = {
            "product_id": "prod_001",
            "name": "Test Product",
            "category": "Electronics",
            "brand": "TestBrand",
            "price": 29.99,
            "rating": 4.5,
            "num_reviews": 100,
            "features": ["Feature A"],
            "description": "A test product.",
        }
        result = format_product(product, compact=False)
        assert "Product ID: prod_001" in result
        assert "Brand: TestBrand" in result

    def test_format_price_history_sampling(self):
        from evaluation.prompts.formatting import format_price_history
        history = [{"day": i, "price": 50.0 + i * 0.1} for i in range(60)]
        result = format_price_history(history)
        # Should auto-sample since > 30 entries
        assert "every 3rd day" in result
        # Should include last entry
        assert f"${history[-1]['price']:.2f}" in result

    def test_format_user_profile(self):
        from evaluation.prompts.formatting import format_user_profile
        profile = {
            "name": "TestUser",
            "age_group": "25-34",
            "budget_range": [50, 200],
            "preferred_categories": ["Electronics", "Books"],
            "preferences": {"price_sensitivity": "medium"},
        }
        result = format_user_profile(profile)
        assert "TestUser" in result
        assert "$50 - $200" in result
