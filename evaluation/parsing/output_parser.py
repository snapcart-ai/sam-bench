"""Output parser for extracting structured predictions from model text.

Tries multiple strategies in order: direct JSON, code fence extraction,
brace extraction with fixup, and task-type-specific fallback regexes.
Returns {} if all strategies fail (scored as 0 by the evaluator).
"""

import json
import re
from typing import Any


def parse_prediction(task_type: str, raw_text: str) -> dict[str, Any]:
    """Parse model output text into a structured prediction dict.

    Args:
        task_type: The SAM-Bench task type (used for fallback parsing).
        raw_text: Raw text output from the model.

    Returns:
        Parsed prediction dict, or {} if parsing fails entirely.
    """
    if not raw_text or not raw_text.strip():
        return {}

    text = raw_text.strip()

    # Strategy 1: Direct JSON parse
    result = _try_direct_json(text)
    if result is not None:
        return result

    # Strategy 2: Code fence extraction
    result = _try_code_fence(text)
    if result is not None:
        return result

    # Strategy 3: Brace extraction with fixup
    result = _try_brace_extraction(text)
    if result is not None:
        return result

    # Strategy 4: Task-type-specific fallback
    result = _try_fallback(task_type, text)
    if result is not None:
        return result

    return {}


def _try_direct_json(text: str) -> dict | None:
    """Try parsing the entire text as JSON."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def _try_code_fence(text: str) -> dict | None:
    """Extract JSON from ```json ... ``` code fences."""
    pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return _try_direct_json(match.group(1).strip())
    return None


def _try_brace_extraction(text: str) -> dict | None:
    """Find outermost { ... } and try to parse with fixups."""
    start = text.find("{")
    if start == -1:
        return None

    # Find matching closing brace
    depth = 0
    end = -1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i
                break

    if end == -1:
        return None

    candidate = text[start:end + 1]

    # Try as-is first
    result = _try_direct_json(candidate)
    if result is not None:
        return result

    # Fixups: trailing commas before } or ]
    fixed = re.sub(r",\s*([}\]])", r"\1", candidate)

    # Fixup: single quotes to double quotes (simple heuristic)
    fixed = re.sub(r"'([^']*)'", r'"\1"', fixed)

    return _try_direct_json(fixed)


def _try_fallback(task_type: str, text: str) -> dict | None:
    """Task-type-specific regex fallback for free-text responses."""
    fallback_fn = _FALLBACKS.get(task_type)
    if fallback_fn:
        return fallback_fn(text)
    return None


def _fallback_price_analysis(text: str) -> dict | None:
    """Extract trend and recommendation from free text."""
    result = {}
    text_lower = text.lower()

    # Trend detection
    trends = ["trending_down", "trending_up", "stable", "seasonal", "volatile"]
    for trend in trends:
        if trend in text_lower or trend.replace("_", " ") in text_lower:
            result["trend"] = trend
            break

    # Recommendation detection
    if "buy_now" in text_lower or "buy now" in text_lower:
        result["recommendation"] = "buy_now"
    elif "wait" in text_lower:
        result["recommendation"] = "wait"

    return result if result else None


def _fallback_review_synthesis(text: str) -> dict | None:
    """Extract sentiment from free text."""
    result = {}
    text_lower = text.lower()

    sentiments = ["positive", "negative", "mixed"]
    for s in sentiments:
        if s in text_lower:
            result["overall_sentiment"] = s
            break

    # Try to extract a summary (first substantial sentence)
    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
    if sentences:
        result["summary"] = sentences[0] + "."

    return result if result else None


def _fallback_purchase_decision(text: str) -> dict | None:
    """Extract product ID and budget fit from free text."""
    result = {}

    # Look for product IDs
    pid_match = re.search(r"(prod_\w+_\d+)", text)
    if pid_match:
        result["decision"] = pid_match.group(1)

    # Budget fit
    text_lower = text.lower()
    if "within budget" in text_lower or "budget fit" in text_lower or "fits budget" in text_lower:
        result["budget_fit"] = True
    elif "over budget" in text_lower or "exceeds budget" in text_lower:
        result["budget_fit"] = False

    return result if result else None


def _fallback_query_understanding(text: str) -> dict | None:
    """Extract intent from free text."""
    result = {}
    text_lower = text.lower()

    intents = ["recommendation", "comparison", "deal_seeking", "purchase_decision", "search"]
    for intent in intents:
        if intent in text_lower or intent.replace("_", " ") in text_lower:
            result["intent"] = intent
            break

    return result if result else None


def _fallback_product_recommendation(text: str) -> dict | None:
    """Extract product IDs from free text."""
    ids = re.findall(r"(prod_\w+_\d+)", text)
    if ids:
        return {"recommended_products": ids[:5]}
    return None


def _fallback_product_comparison(text: str) -> dict | None:
    """Extract winner product ID from free text."""
    pid_match = re.search(r"(prod_\w+_\d+)", text)
    if pid_match:
        return {"winner": pid_match.group(1)}
    return None


def _fallback_attribute_extraction(text: str) -> dict | None:
    """Extract attributes from free text."""
    # This is hard to do generically; return None for now
    return None


def _fallback_personalization(text: str) -> dict | None:
    """Extract ranked product IDs from free text."""
    ids = re.findall(r"(prod_\w+_\d+)", text)
    if ids:
        return {"ranked_products": ids, "top_pick": ids[0]}
    return None


_FALLBACKS = {
    "price_analysis": _fallback_price_analysis,
    "review_synthesis": _fallback_review_synthesis,
    "purchase_decision": _fallback_purchase_decision,
    "query_understanding": _fallback_query_understanding,
    "product_recommendation": _fallback_product_recommendation,
    "product_comparison": _fallback_product_comparison,
    "attribute_extraction": _fallback_attribute_extraction,
    "personalization": _fallback_personalization,
}
