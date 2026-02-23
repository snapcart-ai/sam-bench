"""Prompt templates for each SAM-Bench task type.

Each template function takes the task's input_data dict and returns a
complete prompt string. Templates are tightly coupled to the Evaluator's
expected output keys — this is intentional.
"""

from evaluation.prompts.formatting import (
    format_product,
    format_product_list,
    format_review_list,
    format_user_profile,
    format_price_history,
    format_preferences,
)

_SYSTEM_PREFIX = "You are a shopping assistant AI. Always respond with valid JSON only.\n\n"


def build_prompt(task_type: str, input_data: dict) -> str:
    """Build a prompt for the given task type and input data.

    Args:
        task_type: One of the 8 SAM-Bench task types.
        input_data: The task's input_data dict.

    Returns:
        Complete prompt string.

    Raises:
        ValueError: If task_type is unknown.
    """
    builder = _BUILDERS.get(task_type)
    if builder is None:
        raise ValueError(f"Unknown task type: {task_type}")
    return builder(input_data)


def _build_product_recommendation(input_data: dict) -> str:
    catalog = input_data.get("catalog", [])
    prefs = input_data.get("preferences", {})

    prompt = _SYSTEM_PREFIX
    prompt += "TASK: Recommend the top 5 products from the catalog that best match the user's preferences.\n\n"
    prompt += "USER PREFERENCES:\n"
    prompt += format_preferences(prefs) + "\n\n"
    prompt += "PRODUCT CATALOG:\n"
    prompt += format_product_list(catalog, compact=True) + "\n\n"
    prompt += (
        "Respond with JSON in this exact format:\n"
        '{\n'
        '  "recommended_products": ["product_id_1", "product_id_2", "product_id_3", "product_id_4", "product_id_5"],\n'
        '  "reasoning": "Brief explanation of ranking"\n'
        '}\n'
        "List product IDs in order from most to least recommended."
    )
    return prompt


def _build_product_comparison(input_data: dict) -> str:
    products = input_data.get("products", [])

    prompt = _SYSTEM_PREFIX
    prompt += "TASK: Compare the following products and determine which one is the best overall value.\n\n"
    prompt += "PRODUCTS:\n"
    prompt += format_product_list(products, compact=False) + "\n\n"

    product_ids = [p.get("product_id", "") for p in products]
    prompt += (
        "Respond with JSON in this exact format:\n"
        '{\n'
        '  "comparison": {\n'
        '    "<product_id>": {"name": "...", "price": ..., "rating": ..., "features": [...]},\n'
        '    ...\n'
        '  },\n'
        '  "winner": "<product_id of best value>",\n'
        '  "reasoning": "Brief explanation"\n'
        '}\n'
        f'Valid product IDs: {", ".join(product_ids)}'
    )
    return prompt


def _build_review_synthesis(input_data: dict) -> str:
    product = input_data.get("product", {})
    reviews = input_data.get("reviews", [])

    prompt = _SYSTEM_PREFIX
    prompt += "TASK: Synthesize the following product reviews into a summary.\n\n"
    prompt += "PRODUCT:\n"
    prompt += format_product(product, compact=False) + "\n\n"
    prompt += f"REVIEWS ({len(reviews)} total):\n"
    prompt += format_review_list(reviews) + "\n\n"
    prompt += (
        "Respond with JSON in this exact format:\n"
        '{\n'
        '  "average_rating": <float>,\n'
        '  "overall_sentiment": "<one of: positive, mixed, negative>",\n'
        '  "key_themes": ["theme1", "theme2", ...],\n'
        '  "summary": "A comprehensive summary paragraph"\n'
        '}\n'
        'The overall_sentiment must be one of: "positive", "mixed", "negative".'
    )
    return prompt


def _build_price_analysis(input_data: dict) -> str:
    product = input_data.get("product", {})
    history = input_data.get("price_history", [])

    prompt = _SYSTEM_PREFIX
    prompt += "TASK: Analyze the price history and determine the trend and purchase recommendation.\n\n"
    prompt += "PRODUCT:\n"
    prompt += format_product(product, compact=True) + "\n\n"
    prompt += format_price_history(history) + "\n\n"
    prompt += (
        "Respond with JSON in this exact format:\n"
        '{\n'
        '  "current_price": <float>,\n'
        '  "average_price": <float>,\n'
        '  "min_price": <float>,\n'
        '  "max_price": <float>,\n'
        '  "trend": "<one of: stable, trending_down, trending_up, seasonal, volatile>",\n'
        '  "recommendation": "<one of: buy_now, wait>",\n'
        '  "reasoning": "Brief explanation"\n'
        '}\n'
        'The trend must be one of: "stable", "trending_down", "trending_up", "seasonal", "volatile".\n'
        'The recommendation must be one of: "buy_now", "wait".'
    )
    return prompt


def _build_purchase_decision(input_data: dict) -> str:
    profile = input_data.get("user_profile", {})
    options = input_data.get("options", [])

    prompt = _SYSTEM_PREFIX
    prompt += "TASK: Given the user profile and product options, recommend the best purchase decision.\n\n"
    prompt += "USER PROFILE:\n"
    prompt += format_user_profile(profile) + "\n\n"
    prompt += "PRODUCT OPTIONS:\n"
    prompt += format_product_list(options, compact=False) + "\n\n"

    option_ids = [o.get("product_id", "") for o in options]
    prompt += (
        "Respond with JSON in this exact format:\n"
        '{\n'
        '  "decision": "<product_id of recommended product>",\n'
        '  "justification": "Brief explanation",\n'
        '  "budget_fit": <true or false>\n'
        '}\n'
        f'Valid product IDs: {", ".join(option_ids)}\n'
        "budget_fit should be true if the product price is within the user's budget range."
    )
    return prompt


def _build_attribute_extraction(input_data: dict) -> str:
    description = input_data.get("description", "")

    prompt = _SYSTEM_PREFIX
    prompt += "TASK: Extract product attributes from the following description.\n\n"
    prompt += f"DESCRIPTION:\n{description}\n\n"
    prompt += (
        "Respond with JSON in this exact format:\n"
        '{\n'
        '  "attributes": {\n'
        '    "brand": "<brand name>",\n'
        '    "category": "<product category>",\n'
        '    "features": ["feature1", "feature2", ...],\n'
        '    "price": <price as number if mentioned>\n'
        '  }\n'
        '}\n'
        "Only include attributes that are clearly stated in the description. "
        "The attributes dict may contain: brand, category, features, price."
    )
    return prompt


def _build_query_understanding(input_data: dict) -> str:
    query = input_data.get("query", "")

    prompt = _SYSTEM_PREFIX
    prompt += "TASK: Parse the following shopping query to extract the user's intent and filters.\n\n"
    prompt += f'QUERY: "{query}"\n\n'
    prompt += (
        "Respond with JSON in this exact format:\n"
        '{\n'
        '  "intent": "<one of: recommendation, comparison, deal_seeking, purchase_decision, search>",\n'
        '  "filters": {\n'
        '    "category": "<category if detected>",\n'
        '    "max_price": <number if price limit mentioned>,\n'
        '    "feature": "<specific feature if mentioned>",\n'
        '    "brand": "<brand if mentioned>",\n'
        '    "use_case": "<use case if mentioned>"\n'
        '  },\n'
        '  "product_type": "<type of product being searched>"\n'
        '}\n'
        "Only include filters that are clearly present in the query.\n"
        'Intent must be one of: "recommendation", "comparison", "deal_seeking", "purchase_decision", "search".'
    )
    return prompt


def _build_personalization(input_data: dict) -> str:
    profile = input_data.get("user_profile", {})
    candidates = input_data.get("candidates", [])

    prompt = _SYSTEM_PREFIX
    prompt += "TASK: Rank the candidate products for this user based on their profile and preferences.\n\n"
    prompt += "USER PROFILE:\n"
    prompt += format_user_profile(profile) + "\n\n"
    prompt += f"CANDIDATE PRODUCTS ({len(candidates)}):\n"
    prompt += format_product_list(candidates, compact=True) + "\n\n"
    prompt += (
        "Respond with JSON in this exact format:\n"
        '{\n'
        '  "ranked_products": ["product_id_1", "product_id_2", ...],\n'
        '  "top_pick": "<product_id of #1 recommendation>",\n'
        '  "personalization_factors": ["factor1", "factor2", ...]\n'
        '}\n'
        "List ALL candidate product IDs ranked from most to least recommended for this user."
    )
    return prompt


_BUILDERS = {
    "product_recommendation": _build_product_recommendation,
    "product_comparison": _build_product_comparison,
    "review_synthesis": _build_review_synthesis,
    "price_analysis": _build_price_analysis,
    "purchase_decision": _build_purchase_decision,
    "attribute_extraction": _build_attribute_extraction,
    "query_understanding": _build_query_understanding,
    "personalization": _build_personalization,
}
