"""Baseline adapters for SAM-Bench evaluation.

Two strategies that operate directly on structured data (no LLM):
  - random: Valid-shaped random predictions (absolute floor)
  - heuristic: Simple rule-based predictions per task type
"""

import random as _random
from typing import Any

from evaluation.adapters.base import BaseAdapter


class BaselineAdapter(BaseAdapter):
    """Baseline adapter with random and heuristic strategies.

    Args:
        model: Strategy name — 'random' or 'heuristic'.
        seed: Random seed for reproducibility.
    """

    def __init__(self, model: str = "random", seed: int = 42, **kwargs):
        self.strategy = model
        self.rng = _random.Random(seed)
        if self.strategy not in ("random", "heuristic"):
            raise ValueError(f"Unknown baseline strategy: {self.strategy}. Use 'random' or 'heuristic'.")

    def generate(self, prompt: str) -> str:
        # Baselines don't use prompt/generate pipeline
        return ""

    def predict(self, task: dict) -> dict[str, Any]:
        """Dispatch to strategy-specific prediction method."""
        task_type = task["task_type"]
        method_name = f"_{self.strategy}_{task_type}"
        method = getattr(self, method_name, None)
        if method is None:
            return {}
        try:
            return method(task)
        except Exception:
            return {}

    # ----------------------------------------------------------------
    # Random strategy: valid-shaped random predictions
    # ----------------------------------------------------------------

    def _random_product_recommendation(self, task: dict) -> dict:
        catalog = task["input_data"].get("catalog", [])
        ids = [p["product_id"] for p in catalog]
        self.rng.shuffle(ids)
        return {
            "recommended_products": ids[:5],
            "reasoning": "Random baseline.",
        }

    def _random_product_comparison(self, task: dict) -> dict:
        products = task["input_data"].get("products", [])
        ids = [p["product_id"] for p in products]
        winner = self.rng.choice(ids) if ids else ""
        comparison = {}
        for p in products:
            comparison[p["product_id"]] = {
                "name": p.get("name", ""),
                "price": p.get("price", 0),
                "rating": p.get("rating", 0),
                "features": p.get("features", []),
            }
        return {
            "comparison": comparison,
            "winner": winner,
            "reasoning": "Random baseline.",
        }

    def _random_review_synthesis(self, task: dict) -> dict:
        reviews = task["input_data"].get("reviews", [])
        avg = sum(r.get("rating", 3) for r in reviews) / max(len(reviews), 1)
        sentiment = self.rng.choice(["positive", "mixed", "negative"])
        return {
            "average_rating": round(avg, 1),
            "overall_sentiment": sentiment,
            "key_themes": ["random theme"],
            "summary": "Random baseline summary.",
        }

    def _random_price_analysis(self, task: dict) -> dict:
        history = task["input_data"].get("price_history", [])
        prices = [h["price"] for h in history] if history else [0]
        return {
            "current_price": prices[-1] if prices else 0,
            "average_price": round(sum(prices) / max(len(prices), 1), 2),
            "min_price": round(min(prices), 2) if prices else 0,
            "max_price": round(max(prices), 2) if prices else 0,
            "trend": self.rng.choice(["stable", "trending_down", "trending_up", "seasonal", "volatile"]),
            "recommendation": self.rng.choice(["buy_now", "wait"]),
            "reasoning": "Random baseline.",
        }

    def _random_purchase_decision(self, task: dict) -> dict:
        options = task["input_data"].get("options", [])
        ids = [p["product_id"] for p in options]
        choice = self.rng.choice(ids) if ids else ""
        return {
            "decision": choice,
            "justification": "Random baseline.",
            "budget_fit": self.rng.choice([True, False]),
        }

    def _random_attribute_extraction(self, task: dict) -> dict:
        return {
            "attributes": {
                "brand": "unknown",
                "category": "unknown",
            },
        }

    def _random_query_understanding(self, task: dict) -> dict:
        return {
            "intent": self.rng.choice(["recommendation", "comparison", "deal_seeking", "purchase_decision", "search"]),
            "filters": {"category": self.rng.choice(["Electronics", "Clothing", "Home"])},
            "product_type": "unknown",
        }

    def _random_personalization(self, task: dict) -> dict:
        candidates = task["input_data"].get("candidates", [])
        ids = [c["product_id"] for c in candidates]
        self.rng.shuffle(ids)
        return {
            "ranked_products": ids,
            "top_pick": ids[0] if ids else "",
            "personalization_factors": ["random"],
        }

    # ----------------------------------------------------------------
    # Heuristic strategy: simple rules per task type
    # ----------------------------------------------------------------

    def _heuristic_product_recommendation(self, task: dict) -> dict:
        catalog = task["input_data"].get("catalog", [])
        prefs = task["input_data"].get("preferences", {})
        max_price = prefs.get("max_price", float("inf"))
        min_rating = prefs.get("min_rating", 0)
        pref_features = prefs.get("preferred_features", [])

        scored = []
        for p in catalog:
            score = p.get("rating", 0) * 10
            if p.get("price", float("inf")) <= max_price:
                score += 20
            if p.get("rating", 0) >= min_rating:
                score += 15
            if pref_features:
                matching = sum(1 for f in pref_features if f in p.get("features", []))
                score += matching * 10
            scored.append((p["product_id"], score))

        scored.sort(key=lambda x: -x[1])
        ranked = [s[0] for s in scored[:5]]
        return {
            "recommended_products": ranked,
            "reasoning": "Heuristic: rating + price + feature match.",
        }

    def _heuristic_product_comparison(self, task: dict) -> dict:
        products = task["input_data"].get("products", [])
        if not products:
            return {}

        max_price = max(p.get("price", 1) for p in products)
        best = max(products, key=lambda p: p.get("rating", 0) / (p.get("price", 1) / max_price + 0.1))

        comparison = {}
        for p in products:
            comparison[p["product_id"]] = {
                "name": p.get("name", ""),
                "price": p.get("price", 0),
                "rating": p.get("rating", 0),
                "features": p.get("features", []),
            }
        return {
            "comparison": comparison,
            "winner": best["product_id"],
            "reasoning": f"Best value: {best.get('name', '')} ({best.get('rating', 0)} stars, ${best.get('price', 0)}).",
        }

    def _heuristic_review_synthesis(self, task: dict) -> dict:
        reviews = task["input_data"].get("reviews", [])
        if not reviews:
            return {"average_rating": 0, "overall_sentiment": "mixed", "key_themes": [], "summary": "No reviews."}

        avg = sum(r.get("rating", 3) for r in reviews) / len(reviews)
        sentiments = [r.get("sentiment", "mixed") for r in reviews]
        pos = sentiments.count("positive")
        neg = sentiments.count("negative")
        mix = sentiments.count("mixed")

        if pos > neg and pos > mix:
            overall = "positive"
        elif neg > pos:
            overall = "negative"
        else:
            overall = "mixed"

        key_themes = list(set(r.get("text", "").split(".")[0].strip() for r in reviews[:3]))

        product_name = task["input_data"].get("product", {}).get("name", "product")
        return {
            "average_rating": round(avg, 1),
            "overall_sentiment": overall,
            "key_themes": key_themes,
            "summary": (
                f"Based on {len(reviews)} reviews, the {product_name} receives "
                f"an average rating of {round(avg, 1)}/5. "
                f"Overall sentiment is {overall} with {pos} positive, "
                f"{mix} mixed, and {neg} negative reviews."
            ),
        }

    def _heuristic_price_analysis(self, task: dict) -> dict:
        history = task["input_data"].get("price_history", [])
        if not history:
            return {}

        prices = [h["price"] for h in history]
        current = prices[-1]
        avg_price = sum(prices) / len(prices)
        min_p = min(prices)
        max_p = max(prices)

        # Detect trend from price series
        n = len(prices)
        if n < 5:
            trend = "stable"
        else:
            first_half_avg = sum(prices[:n // 2]) / (n // 2)
            second_half_avg = sum(prices[n // 2:]) / (n - n // 2)
            diff_pct = (second_half_avg - first_half_avg) / first_half_avg if first_half_avg else 0

            # Check for seasonality via zero-crossings of detrended series
            detrended = [p - avg_price for p in prices]
            crossings = sum(1 for i in range(1, len(detrended)) if detrended[i] * detrended[i - 1] < 0)

            # Check volatility
            variance = sum((p - avg_price) ** 2 for p in prices) / n
            cv = (variance ** 0.5) / avg_price if avg_price else 0

            if crossings > n * 0.15 and cv > 0.05:
                if crossings > n * 0.25:
                    trend = "seasonal"
                else:
                    trend = "volatile"
            elif diff_pct < -0.05:
                trend = "trending_down"
            elif diff_pct > 0.05:
                trend = "trending_up"
            else:
                trend = "stable"

        # Recommendation logic matching the task generator
        if trend in ("trending_down", "seasonal") and current < avg_price:
            recommendation = "buy_now"
        elif trend == "trending_up":
            recommendation = "buy_now"
        elif trend == "volatile" and current < avg_price * 0.95:
            recommendation = "buy_now"
        else:
            recommendation = "wait"

        return {
            "current_price": current,
            "average_price": round(avg_price, 2),
            "min_price": round(min_p, 2),
            "max_price": round(max_p, 2),
            "trend": trend,
            "recommendation": recommendation,
            "reasoning": f"Trend: {trend}. Current ${current:.2f} vs avg ${avg_price:.2f}.",
        }

    def _heuristic_purchase_decision(self, task: dict) -> dict:
        profile = task["input_data"].get("user_profile", {})
        options = task["input_data"].get("options", [])
        if not options:
            return {}

        budget_max = profile.get("budget_range", [0, float("inf")])[1]
        in_budget = [p for p in options if p.get("price", float("inf")) <= budget_max]

        if in_budget:
            best = max(in_budget, key=lambda p: p.get("rating", 0))
        else:
            best = min(options, key=lambda p: p.get("price", float("inf")))

        return {
            "decision": best["product_id"],
            "justification": f"Best rated option within budget: {best.get('name', '')}.",
            "budget_fit": best.get("price", float("inf")) <= budget_max,
        }

    def _heuristic_attribute_extraction(self, task: dict) -> dict:
        description = task["input_data"].get("description", "")

        attributes: dict[str, Any] = {}

        # Extract brand — typically first capitalized word before a known product type word
        words = description.split()
        if words and words[0] == "The" and len(words) > 1:
            # "The <Brand> <ProductType>..." pattern
            # Try to find brand from known pattern
            pass

        # Look for price
        import re
        price_match = re.search(r"\$(\d+(?:\.\d{1,2})?)", description)
        if price_match:
            attributes["price"] = float(price_match.group(1))

        # Look for category — check known category names
        categories = ["Electronics", "Clothing", "Home", "Kitchen", "Sports",
                       "Beauty", "Books", "Toys", "Automotive", "Garden"]
        desc_lower = description.lower()
        for cat in categories:
            if cat.lower() in desc_lower:
                attributes["category"] = cat
                break

        # Look for brand — check known brand names in the text
        from sam_bench.tasks import _BRAND_BANK
        for cat_brands in _BRAND_BANK.values():
            for brand in cat_brands:
                if brand in description:
                    attributes["brand"] = brand
                    break
            if "brand" in attributes:
                break

        # Look for features — check known features in the text
        from sam_bench.tasks import _FEATURE_BANK
        found_features = []
        for cat_features in _FEATURE_BANK.values():
            for feature in cat_features:
                if feature.lower() in desc_lower:
                    found_features.append(feature)
        if found_features:
            attributes["features"] = found_features

        return {"attributes": attributes}

    def _heuristic_query_understanding(self, task: dict) -> dict:
        query = task["input_data"].get("query", "").lower()

        # Intent detection
        if "compare" in query or " vs " in query:
            intent = "comparison"
        elif "best" in query or "top" in query or "recommend" in query:
            intent = "recommendation"
        elif "deal" in query or "discount" in query or "cheap" in query:
            intent = "deal_seeking"
        elif "which" in query or "should" in query:
            intent = "purchase_decision"
        else:
            intent = "search"

        # Filter extraction
        import re
        filters: dict[str, Any] = {}

        # Category
        categories = ["electronics", "clothing", "home", "kitchen", "sports",
                       "beauty", "books", "toys", "automotive", "garden"]
        for cat in categories:
            if cat in query:
                filters["category"] = cat.title()
                break

        # Max price
        price_match = re.search(r"under\s*\$?(\d+)", query)
        if price_match:
            filters["max_price"] = int(price_match.group(1))

        return {
            "intent": intent,
            "filters": filters,
            "product_type": "unknown",
        }

    def _heuristic_personalization(self, task: dict) -> dict:
        profile = task["input_data"].get("user_profile", {})
        candidates = task["input_data"].get("candidates", [])
        if not candidates:
            return {}

        budget_max = profile.get("budget_range", [0, float("inf")])[1]
        budget_min = profile.get("budget_range", [0, 0])[0]
        min_rating = profile.get("preferences", {}).get("prefers_reviews_above", 3.5)
        pref_cats = profile.get("preferred_categories", [])

        scored = []
        for c in candidates:
            score = 0.0
            if c.get("price", float("inf")) <= budget_max:
                score += 30
                if c.get("price", 0) >= budget_min:
                    score += 10
            if c.get("rating", 0) >= min_rating:
                score += 20
            if c.get("category", "") in pref_cats:
                score += 15
            score += c.get("rating", 0) * 3
            scored.append((c["product_id"], score))

        scored.sort(key=lambda x: -x[1])
        ranked = [s[0] for s in scored]

        return {
            "ranked_products": ranked,
            "top_pick": ranked[0] if ranked else "",
            "personalization_factors": ["budget_fit", "rating_preference", "category_match"],
        }
