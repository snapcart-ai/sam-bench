"""Input data formatters for SAM-Bench prompt construction.

Pure functions that convert structured task data into readable text
for inclusion in model prompts.
"""

from typing import Any


def format_product(product: dict, compact: bool = False) -> str:
    """Format a single product dict into readable text.

    Args:
        product: Product dict with name, price, rating, features, etc.
        compact: If True, single-line format; if False, multi-line detail.

    Returns:
        Formatted product string.
    """
    pid = product.get("product_id", "unknown")
    name = product.get("name", "Unknown Product")
    price = product.get("price", 0)
    rating = product.get("rating", 0)
    num_reviews = product.get("num_reviews", 0)
    features = product.get("features", [])

    if compact:
        feat_str = ", ".join(features[:3])
        return f"[{pid}] {name} - ${price:.2f} ({rating}/5, {num_reviews} reviews) | {feat_str}"

    lines = [
        f"Product ID: {pid}",
        f"Name: {name}",
        f"Category: {product.get('category', 'N/A')}",
        f"Brand: {product.get('brand', 'N/A')}",
        f"Price: ${price:.2f}",
        f"Rating: {rating}/5 ({num_reviews} reviews)",
        f"Features: {', '.join(features)}",
    ]
    desc = product.get("description")
    if desc:
        lines.append(f"Description: {desc}")
    return "\n".join(lines)


def format_product_list(products: list[dict], compact: bool = True) -> str:
    """Format a list of products.

    Args:
        products: List of product dicts.
        compact: If True, one line per product; if False, detailed blocks.

    Returns:
        Formatted product list string.
    """
    if compact:
        lines = [format_product(p, compact=True) for p in products]
        return "\n".join(lines)

    blocks = []
    for i, p in enumerate(products, 1):
        blocks.append(f"--- Product {i} ---\n{format_product(p, compact=False)}")
    return "\n\n".join(blocks)


def format_review_list(reviews: list[dict]) -> str:
    """Format a list of reviews into readable text.

    Args:
        reviews: List of review dicts with rating, text, sentiment.

    Returns:
        Formatted reviews string.
    """
    lines = []
    for i, r in enumerate(reviews, 1):
        rating = r.get("rating", "?")
        text = r.get("text", "")
        sentiment = r.get("sentiment", "unknown")
        lines.append(f"Review {i} ({rating}/5, {sentiment}): {text}")
    return "\n".join(lines)


def format_user_profile(profile: dict) -> str:
    """Format a user profile dict into readable text.

    Args:
        profile: User profile dict with budget, preferences, etc.

    Returns:
        Formatted profile string.
    """
    name = profile.get("name", "User")
    age = profile.get("age_group", "N/A")
    budget = profile.get("budget_range", [0, 0])
    categories = profile.get("preferred_categories", [])
    prefs = profile.get("preferences", {})

    lines = [
        f"Name: {name}",
        f"Age Group: {age}",
        f"Budget: ${budget[0]:.0f} - ${budget[1]:.0f}",
        f"Preferred Categories: {', '.join(categories)}",
    ]
    if prefs:
        lines.append(f"Preferences: {format_preferences(prefs)}")
    history = profile.get("purchase_history", [])
    if history:
        lines.append(f"Purchase History: {', '.join(history[:5])}")
        if len(history) > 5:
            lines[-1] += f" (and {len(history) - 5} more)"
    return "\n".join(lines)


def format_price_history(history: list[dict], sample_every: int = 1) -> str:
    """Format a price history time series.

    Args:
        history: List of {day, price} dicts.
        sample_every: Sample every Nth entry (for long histories).

    Returns:
        Formatted price history string.
    """
    if not history:
        return "No price history available."

    # Auto-sample for long histories
    if sample_every == 1 and len(history) > 30:
        sample_every = 3

    sampled = history[::sample_every]
    # Always include the last entry
    if sampled[-1] != history[-1]:
        sampled.append(history[-1])

    lines = [f"Day {h['day']:3d}: ${h['price']:.2f}" for h in sampled]

    header = f"Price history ({len(history)} days"
    if sample_every > 1:
        header += f", showing every {sample_every}{'rd' if sample_every == 3 else 'th'} day"
    header += "):"

    return header + "\n" + "\n".join(lines)


def format_preferences(prefs: dict[str, Any]) -> str:
    """Format a preferences dict as key-value pairs.

    Args:
        prefs: Dictionary of preference key-value pairs.

    Returns:
        Formatted preferences string.
    """
    parts = []
    for k, v in prefs.items():
        key_label = k.replace("_", " ").title()
        parts.append(f"{key_label}: {v}")
    return ", ".join(parts)
