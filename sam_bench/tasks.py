"""Task definitions, taxonomy, and generators for SAM-Bench.

Generates 1200+ benchmark tasks across 8 task types and 3 difficulty levels.
All generation is programmatic with seed-based reproducibility.
"""

import json
import random
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any

TASK_TYPES = [
    "product_recommendation",
    "product_comparison",
    "review_synthesis",
    "price_analysis",
    "purchase_decision",
    "attribute_extraction",
    "query_understanding",
    "personalization",
]

DIFFICULTIES = ["easy", "medium", "hard"]

CATEGORIES = [
    "Electronics",
    "Clothing",
    "Home",
    "Kitchen",
    "Sports",
    "Beauty",
    "Books",
    "Toys",
    "Automotive",
    "Garden",
]

# ---------------------------------------------------------------------------
# Product catalog templates
# ---------------------------------------------------------------------------

_BRAND_BANK = {
    "Electronics": ["TechPro", "VoltEdge", "NovaTech", "DigitalMax", "ClearView", "SoundWave", "ByteForce", "PixelCore"],
    "Clothing": ["UrbanThread", "NorthStyle", "PureComfort", "ClassicWear", "ActiveEdge", "SilkLine", "ModernFit", "TrailReady"],
    "Home": ["HomeNest", "CozyLiving", "PureSpace", "BrightHome", "ComfortZone", "NeatLife", "WarmGlow", "CleanAir"],
    "Kitchen": ["ChefMaster", "CookPro", "FreshPrep", "KitchenElite", "FlavorMax", "QuickChef", "SteelCraft", "BlendWorks"],
    "Sports": ["PeakFit", "TrailBlazer", "FlexForce", "IronGrip", "SwiftMove", "EndurePro", "PowerStride", "AquaGlide"],
    "Beauty": ["GlowEssence", "PureSkin", "VelvetTouch", "RadiantCare", "FreshFace", "SilkGlow", "NaturBlend", "ClearDerm"],
    "Books": ["PageTurn Press", "Horizon Books", "Stellar Publishing", "Inkwell House", "Bright Leaf", "Core Texts", "Elm Press", "Arc Books"],
    "Toys": ["FunZone", "PlaySmart", "ToyVenture", "BrightBlock", "KidsCraft", "MegaBuild", "StarPlay", "WonderKit"],
    "Automotive": ["AutoElite", "RoadMaster", "TurboFit", "DriveMax", "GearPro", "ShieldGuard", "MotorCraft", "SpeedTech"],
    "Garden": ["GreenThumb", "BloomCraft", "GardenPro", "NaturGrow", "SunLeaf", "EarthWorks", "PlantJoy", "FloraPrime"],
}

_PRODUCT_TEMPLATES = {
    "Electronics": [
        "{brand} Wireless Earbuds {tier}",
        "{brand} Bluetooth Speaker {tier}",
        "{brand} 4K Monitor {size}\"",
        "{brand} Mechanical Keyboard {tier}",
        "{brand} Wireless Mouse {tier}",
        "{brand} USB-C Hub {tier}",
        "{brand} Portable Charger {capacity}mAh",
        "{brand} Noise-Canceling Headphones {tier}",
        "{brand} Webcam {resolution}",
        "{brand} Smart Watch {tier}",
    ],
    "Clothing": [
        "{brand} Running Shoes {tier}",
        "{brand} Winter Jacket {tier}",
        "{brand} Cotton T-Shirt {tier}",
        "{brand} Hiking Boots {tier}",
        "{brand} Casual Hoodie {tier}",
        "{brand} Denim Jeans {tier}",
        "{brand} Athletic Shorts {tier}",
        "{brand} Wool Sweater {tier}",
        "{brand} Rain Coat {tier}",
        "{brand} Dress Shirt {tier}",
    ],
    "Home": [
        "{brand} Memory Foam Pillow {tier}",
        "{brand} LED Desk Lamp {tier}",
        "{brand} Air Purifier {tier}",
        "{brand} Robot Vacuum {tier}",
        "{brand} Weighted Blanket {weight}lb",
        "{brand} Blackout Curtains {tier}",
        "{brand} Essential Oil Diffuser {tier}",
        "{brand} Storage Organizer {tier}",
        "{brand} Smart Thermostat {tier}",
        "{brand} Bedside Table {tier}",
    ],
    "Kitchen": [
        "{brand} Stainless Steel Knife Set {tier}",
        "{brand} Non-Stick Pan Set {tier}",
        "{brand} Blender {tier}",
        "{brand} Coffee Maker {tier}",
        "{brand} Air Fryer {tier}",
        "{brand} Toaster Oven {tier}",
        "{brand} Food Processor {tier}",
        "{brand} Electric Kettle {tier}",
        "{brand} Cutting Board Set {tier}",
        "{brand} Stand Mixer {tier}",
    ],
    "Sports": [
        "{brand} Yoga Mat {tier}",
        "{brand} Resistance Bands Set {tier}",
        "{brand} Dumbbell Set {weight}lb",
        "{brand} Jump Rope {tier}",
        "{brand} Foam Roller {tier}",
        "{brand} Water Bottle {tier}",
        "{brand} Gym Bag {tier}",
        "{brand} Pull-Up Bar {tier}",
        "{brand} Ab Roller {tier}",
        "{brand} Exercise Ball {tier}",
    ],
    "Beauty": [
        "{brand} Facial Moisturizer {tier}",
        "{brand} Sunscreen SPF {spf}",
        "{brand} Vitamin C Serum {tier}",
        "{brand} Hair Conditioner {tier}",
        "{brand} Body Lotion {tier}",
        "{brand} Eye Cream {tier}",
        "{brand} Face Wash {tier}",
        "{brand} Lip Balm Set {tier}",
        "{brand} Night Cream {tier}",
        "{brand} Shampoo {tier}",
    ],
    "Books": [
        "{brand} Guide to Machine Learning",
        "{brand} Data Science Handbook",
        "{brand} Python Programming {tier} Edition",
        "{brand} Web Development Fundamentals",
        "{brand} Cloud Computing Essentials",
        "{brand} Algorithms & Data Structures",
        "{brand} System Design Interview Guide",
        "{brand} DevOps Practices Manual",
        "{brand} Cybersecurity Basics",
        "{brand} AI Ethics & Society",
    ],
    "Toys": [
        "{brand} Building Block Set ({count} pieces)",
        "{brand} Remote Control Car {tier}",
        "{brand} Science Experiment Kit {tier}",
        "{brand} Art Supply Set {tier}",
        "{brand} Board Game Collection {tier}",
        "{brand} Puzzle Set ({count} pieces)",
        "{brand} Action Figure Set {tier}",
        "{brand} Craft Kit {tier}",
        "{brand} Outdoor Play Set {tier}",
        "{brand} Educational Tablet {tier}",
    ],
    "Automotive": [
        "{brand} Dash Cam {tier}",
        "{brand} Car Phone Mount {tier}",
        "{brand} Tire Pressure Monitor {tier}",
        "{brand} Jump Starter {tier}",
        "{brand} Car Vacuum {tier}",
        "{brand} Seat Covers {tier}",
        "{brand} LED Headlight Kit {tier}",
        "{brand} Car Air Freshener Set {tier}",
        "{brand} Trunk Organizer {tier}",
        "{brand} Windshield Sun Shade {tier}",
    ],
    "Garden": [
        "{brand} Pruning Shears {tier}",
        "{brand} Garden Hose {length}ft",
        "{brand} Potting Soil Mix {tier}",
        "{brand} Seed Starter Kit {tier}",
        "{brand} Solar Garden Lights {tier}",
        "{brand} Compost Bin {tier}",
        "{brand} Raised Garden Bed {tier}",
        "{brand} Watering Can {tier}",
        "{brand} Garden Tool Set {tier}",
        "{brand} Plant Pots Set {tier}",
    ],
}

_FEATURE_BANK = {
    "Electronics": [
        "Bluetooth 5.3", "USB-C charging", "40-hour battery life", "Active noise cancellation",
        "IPX5 water resistant", "Touch controls", "Multi-device pairing", "Low latency mode",
        "Built-in microphone", "Compact design", "Fast charging", "Memory foam ear tips",
        "360-degree sound", "Voice assistant support", "Wireless charging case",
    ],
    "Clothing": [
        "Breathable mesh", "Moisture-wicking", "4-way stretch", "Reinforced stitching",
        "Machine washable", "UV protection", "Reflective details", "Zippered pockets",
        "Adjustable waist", "Lightweight design", "Waterproof", "Insulated lining",
        "Odor-resistant", "Quick-dry fabric", "Ergonomic fit",
    ],
    "Home": [
        "HEPA filter", "Smart app control", "Energy efficient", "Whisper-quiet operation",
        "Auto shut-off", "LED display", "Remote control", "Timer function",
        "Adjustable settings", "Easy to clean", "Compact design", "Eco-friendly materials",
        "Child-safe", "Night mode", "Dual-zone control",
    ],
    "Kitchen": [
        "Dishwasher safe", "Non-stick coating", "Heat-resistant handles", "Stainless steel",
        "BPA-free", "Multiple speed settings", "Easy-pour spout", "Digital display",
        "Auto-clean function", "Compact storage", "Even heat distribution", "Cool-touch exterior",
        "Drip-free design", "Programmable timer", "Large capacity",
    ],
    "Sports": [
        "Non-slip surface", "Adjustable resistance", "Ergonomic grip", "Portable design",
        "Sweat-resistant", "Durable construction", "Includes carrying case", "Multi-exercise",
        "High-density foam", "Steel core", "Double-stitched", "Anti-burst rated",
        "Cushioned padding", "Quick setup", "Space-saving",
    ],
    "Beauty": [
        "Dermatologist tested", "Fragrance-free", "Non-comedogenic", "Paraben-free",
        "Cruelty-free", "Hypoallergenic", "Organic ingredients", "Vitamin E enriched",
        "SPF protection", "Travel size available", "Pump dispenser", "Long-lasting",
        "All skin types", "Clinically proven", "Recyclable packaging",
    ],
    "Books": [
        "500+ pages", "Code examples included", "Updated for 2024", "Beginner-friendly",
        "Expert insights", "Practice exercises", "Real-world case studies", "Illustrated",
        "Index included", "Companion website", "Peer-reviewed", "Award-winning author",
        "Includes cheat sheets", "Digital resources", "Multiple formats",
    ],
    "Toys": [
        "Age-appropriate", "Non-toxic materials", "Educational", "STEM-focused",
        "Batteries included", "Easy assembly", "Durable plastic", "Bright colors",
        "Multiple play modes", "Parent-approved", "Award-winning", "Expandable sets",
        "Storage container included", "Indoor/outdoor use", "Promotes creativity",
    ],
    "Automotive": [
        "Universal fit", "Easy installation", "12V compatible", "Weatherproof",
        "HD recording", "Night vision", "Compact design", "LED display",
        "Auto power-on", "Anti-slip base", "Adjustable mount", "Durable materials",
        "Impact-resistant", "GPS enabled", "Voice control",
    ],
    "Garden": [
        "Rust-resistant", "Ergonomic handle", "UV-protected", "Weather-resistant",
        "Eco-friendly", "Self-watering", "Expandable", "Lightweight",
        "Heavy-duty", "Solar-powered", "Quick-connect", "Adjustable height",
        "Drainage holes", "Frost-resistant", "Easy assembly",
    ],
}

_REVIEW_TEMPLATES_POSITIVE = [
    "Absolutely love this {product_type}! {feature} works perfectly. Would definitely recommend to anyone looking for quality.",
    "Great value for the price. The {feature} is a nice touch. Been using it for a few weeks and very satisfied.",
    "Exceeded my expectations. {feature} is exactly what I needed. Build quality is impressive for this price range.",
    "Five stars! The {feature} makes this stand out from competitors. Easy to set up and works as advertised.",
    "Best {product_type} I've owned. {feature} is a game changer. Highly recommend!",
    "Purchased this after reading reviews and I'm glad I did. {feature} is excellent. Shipped quickly too.",
    "Impressed with the quality. {feature} works flawlessly. Worth every penny.",
    "My family loves this {product_type}. {feature} is our favorite part. Already recommended it to friends.",
]

_REVIEW_TEMPLATES_MIXED = [
    "Decent {product_type} overall. {feature} is good but the build quality could be better. Still worth the price.",
    "Works fine for basic needs. {feature} is nice, but I expected more at this price point. Average overall.",
    "Mixed feelings. {feature} is great, but setup was frustrating. Once running, it performs adequately.",
    "Good but not great. {feature} is the highlight, however there are some minor quality issues. Acceptable.",
    "It does what it says. {feature} is solid. Lost a star because the instructions were unclear. Decent purchase.",
    "Three stars. {feature} meets expectations but the overall design feels cheap. Does the job though.",
]

_REVIEW_TEMPLATES_NEGATIVE = [
    "Disappointed with this {product_type}. {feature} didn't work as described. Returning it.",
    "Not worth the price. {feature} is underwhelming and build quality is poor. Would not recommend.",
    "Had issues from day one. {feature} barely functions. Customer service was unhelpful. Avoid.",
    "Broke after two weeks. {feature} was the only decent part. Save your money and look elsewhere.",
    "Regret this purchase. {feature} is mediocre at best. Much better options available at this price.",
]

_QUERY_TEMPLATES = [
    "best {category} under ${max_price}",
    "top rated {product_type} for {use_case}",
    "{product_type} with {feature}",
    "cheap {product_type} that {requirement}",
    "compare {product_type} options for {use_case}",
    "which {product_type} should I buy for {use_case}",
    "{product_type} deals and discounts",
    "most popular {category} products {year}",
    "{brand} vs {brand2} {product_type}",
    "waterproof {product_type} under ${max_price}",
    "lightweight {product_type} for travel",
    "professional grade {product_type}",
    "{product_type} with best battery life",
    "beginner {product_type} recommendations",
    "premium {product_type} worth the price",
]

_USE_CASES = [
    "daily commute", "home office", "outdoor adventures", "gym workouts",
    "travel", "kids", "beginners", "professionals", "seniors",
    "small apartments", "large families", "students", "gifts",
    "camping", "marathon training", "meal prep", "home renovation",
]

_USER_NAMES = [
    "Alex", "Jordan", "Sam", "Taylor", "Morgan", "Casey", "Riley", "Quinn",
    "Avery", "Harper", "Skyler", "Dakota", "Reese", "Finley", "Emery", "Rowan",
]


@dataclass
class Product:
    """A generated product for benchmark tasks."""
    product_id: str
    name: str
    category: str
    brand: str
    price: float
    rating: float
    num_reviews: int
    features: list[str]
    description: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Review:
    """A generated product review."""
    review_id: str
    product_id: str
    rating: int
    text: str
    sentiment: str  # positive, mixed, negative

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class UserProfile:
    """A generated user profile for personalization tasks."""
    user_id: str
    name: str
    age_group: str
    budget_range: tuple[float, float]
    preferred_categories: list[str]
    purchase_history: list[str]
    preferences: dict[str, Any]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["budget_range"] = list(d["budget_range"])
        return d


@dataclass
class Task:
    """A single benchmark task."""
    task_id: str
    task_type: str
    difficulty: str
    input_data: dict[str, Any]
    expected_output: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class CatalogGenerator:
    """Generates a synthetic product catalog."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self._products: list[Product] = []
        self._products_by_category: dict[str, list[Product]] = {}

    def generate(self, num_per_category: int = 50) -> list[Product]:
        """Generate the full product catalog."""
        self._products = []
        self._products_by_category = {cat: [] for cat in CATEGORIES}

        tier_names = ["Basic", "Standard", "Pro", "Elite", "Ultra"]
        sizes = ["24", "27", "32"]
        capacities = ["5000", "10000", "20000"]
        resolutions = ["720p", "1080p", "4K"]
        weights_blanket = ["10", "15", "20"]
        weights_dumbbell = ["10", "25", "40", "60"]
        spf_values = ["30", "50", "70"]
        counts = ["100", "250", "500", "1000"]
        lengths = ["25", "50", "100"]

        for category in CATEGORIES:
            templates = _PRODUCT_TEMPLATES[category]
            brands = _BRAND_BANK[category]
            features_pool = _FEATURE_BANK[category]

            for i in range(num_per_category):
                template = templates[i % len(templates)]
                brand = brands[i % len(brands)]

                name = template.format(
                    brand=brand,
                    tier=self.rng.choice(tier_names),
                    size=self.rng.choice(sizes),
                    capacity=self.rng.choice(capacities),
                    resolution=self.rng.choice(resolutions),
                    weight=self.rng.choice(weights_blanket if category == "Home" else weights_dumbbell),
                    spf=self.rng.choice(spf_values),
                    count=self.rng.choice(counts),
                    length=self.rng.choice(lengths),
                )

                # Price based on category and variation
                base_prices = {
                    "Electronics": 80, "Clothing": 60, "Home": 70, "Kitchen": 55,
                    "Sports": 35, "Beauty": 25, "Books": 30, "Toys": 30,
                    "Automotive": 45, "Garden": 35,
                }
                base = base_prices[category]
                price = round(base * self.rng.uniform(0.3, 3.5), 2)

                rating = round(self.rng.uniform(2.5, 5.0), 1)
                rating = min(rating, 5.0)
                num_reviews = self.rng.randint(10, 5000)

                num_features = self.rng.randint(3, 6)
                features = self.rng.sample(features_pool, min(num_features, len(features_pool)))

                description = (
                    f"The {name} offers {features[0].lower()} and {features[1].lower()}. "
                    f"Designed for {self.rng.choice(_USE_CASES)}, this {category.lower()} product "
                    f"has earned a {rating}-star rating from {num_reviews} customers."
                )

                product = Product(
                    product_id=f"prod_{category.lower()}_{i:03d}",
                    name=name,
                    category=category,
                    brand=brand,
                    price=price,
                    rating=rating,
                    num_reviews=num_reviews,
                    features=features,
                    description=description,
                )
                self._products.append(product)
                self._products_by_category[category].append(product)

        return self._products

    @property
    def products(self) -> list[Product]:
        return self._products

    def get_by_category(self, category: str) -> list[Product]:
        return self._products_by_category.get(category, [])

    def get_random_products(self, n: int, category: str | None = None) -> list[Product]:
        pool = self.get_by_category(category) if category else self._products
        return self.rng.sample(pool, min(n, len(pool)))


class ReviewGenerator:
    """Generates synthetic product reviews."""

    def __init__(self, rng: random.Random):
        self.rng = rng

    def generate_reviews(self, product: Product, count: int = 5) -> list[Review]:
        reviews = []
        for i in range(count):
            sentiment_roll = self.rng.random()
            if sentiment_roll < 0.5:
                sentiment = "positive"
                rating = self.rng.randint(4, 5)
                template = self.rng.choice(_REVIEW_TEMPLATES_POSITIVE)
            elif sentiment_roll < 0.8:
                sentiment = "mixed"
                rating = self.rng.randint(2, 4)
                template = self.rng.choice(_REVIEW_TEMPLATES_MIXED)
            else:
                sentiment = "negative"
                rating = self.rng.randint(1, 2)
                template = self.rng.choice(_REVIEW_TEMPLATES_NEGATIVE)

            feature = self.rng.choice(product.features)
            product_type = product.name.split(" ", 1)[-1].split(" ")[0].lower()

            text = template.format(product_type=product_type, feature=feature)
            review = Review(
                review_id=f"rev_{product.product_id}_{i:02d}",
                product_id=product.product_id,
                rating=rating,
                text=text,
                sentiment=sentiment,
            )
            reviews.append(review)
        return reviews


class UserProfileGenerator:
    """Generates synthetic user profiles."""

    def __init__(self, rng: random.Random, catalog: CatalogGenerator):
        self.rng = rng
        self.catalog = catalog

    def generate_profile(self) -> UserProfile:
        age_groups = ["18-24", "25-34", "35-44", "45-54", "55+"]
        budget_ranges = [
            (10, 50), (20, 100), (50, 200), (100, 500), (200, 1000),
        ]

        name = self.rng.choice(_USER_NAMES)
        age_group = self.rng.choice(age_groups)
        budget = self.rng.choice(budget_ranges)
        num_pref_cats = self.rng.randint(2, 4)
        pref_cats = self.rng.sample(CATEGORIES, num_pref_cats)

        history_products = self.catalog.get_random_products(self.rng.randint(3, 10))
        history = [p.product_id for p in history_products]

        preferences = {
            "price_sensitivity": self.rng.choice(["low", "medium", "high"]),
            "brand_loyalty": self.rng.choice(["low", "medium", "high"]),
            "eco_conscious": self.rng.choice([True, False]),
            "prefers_reviews_above": self.rng.choice([3.5, 4.0, 4.5]),
        }

        return UserProfile(
            user_id=f"user_{self.rng.randint(1000, 9999)}",
            name=name,
            age_group=age_group,
            budget_range=budget,
            preferred_categories=pref_cats,
            purchase_history=history,
            preferences=preferences,
        )


class PriceHistoryGenerator:
    """Generates synthetic price time series."""

    def __init__(self, rng: random.Random):
        self.rng = rng

    def generate(self, base_price: float, days: int = 90,
                 pattern: str = "stable") -> list[dict]:
        """Generate a price history time series.

        Patterns: stable, trending_down, trending_up, seasonal, volatile
        """
        history = []
        price = base_price

        for day in range(days):
            if pattern == "stable":
                noise = self.rng.gauss(0, base_price * 0.02)
                price = base_price + noise
            elif pattern == "trending_down":
                drift = -base_price * 0.003
                noise = self.rng.gauss(0, base_price * 0.01)
                price = base_price + drift * day + noise
            elif pattern == "trending_up":
                drift = base_price * 0.002
                noise = self.rng.gauss(0, base_price * 0.01)
                price = base_price + drift * day + noise
            elif pattern == "seasonal":
                import math
                seasonal = base_price * 0.15 * math.sin(2 * math.pi * day / 30)
                noise = self.rng.gauss(0, base_price * 0.02)
                price = base_price + seasonal + noise
            elif pattern == "volatile":
                change = self.rng.gauss(0, base_price * 0.05)
                price = max(base_price * 0.5, price + change)

            price = max(price, base_price * 0.3)
            history.append({
                "day": day,
                "price": round(price, 2),
            })

        return history


class TaskGenerator:
    """Main task generator for SAM-Bench."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = random.Random(seed)
        self.catalog = CatalogGenerator(self.rng)
        self.review_gen = ReviewGenerator(self.rng)
        self.profile_gen = UserProfileGenerator(self.rng, self.catalog)
        self.price_gen = PriceHistoryGenerator(self.rng)
        self._task_counter = 0

    def _next_id(self) -> str:
        self._task_counter += 1
        return f"sam_bench_{self._task_counter:04d}"

    def generate_all(self, tasks_per_type: int | dict[str, int] = 150) -> list[Task]:
        """Generate all benchmark tasks.

        Args:
            tasks_per_type: Number of tasks per task type (split across
                difficulties).  Can be a single int applied to all types or a
                dict mapping task-type names to counts.

        Returns:
            List of Task objects.
        """
        self.catalog.generate(num_per_category=50)
        tasks: list[Task] = []

        for task_type in TASK_TYPES:
            n = tasks_per_type[task_type] if isinstance(tasks_per_type, dict) else tasks_per_type
            per_difficulty = n // 3
            remainder = n % 3

            for diff_idx, difficulty in enumerate(DIFFICULTIES):
                count = per_difficulty + (1 if diff_idx < remainder else 0)
                generator = getattr(self, f"_generate_{task_type}")
                for _ in range(count):
                    task = generator(difficulty)
                    tasks.append(task)

        self.rng.shuffle(tasks)
        return tasks

    # ----- Product Recommendation -----

    def _generate_product_recommendation(self, difficulty: str) -> Task:
        if difficulty == "easy":
            category = self.rng.choice(CATEGORIES)
            catalog = [p.to_dict() for p in self.catalog.get_random_products(5, category)]
            preferences = {"category": category, "max_price": self.rng.choice([50, 100, 200])}
        elif difficulty == "medium":
            category = self.rng.choice(CATEGORIES)
            catalog = [p.to_dict() for p in self.catalog.get_random_products(15, category)]
            preferences = {
                "category": category,
                "max_price": self.rng.choice([100, 200, 500]),
                "min_rating": self.rng.choice([3.5, 4.0, 4.5]),
                "preferred_features": self.rng.sample(
                    _FEATURE_BANK[category], self.rng.randint(1, 3)
                ),
            }
        else:
            categories = self.rng.sample(CATEGORIES, 3)
            catalog = []
            for cat in categories:
                catalog.extend([p.to_dict() for p in self.catalog.get_random_products(10, cat)])
            preferences = {
                "categories": categories,
                "max_price": self.rng.choice([200, 500, 1000]),
                "min_rating": self.rng.choice([4.0, 4.5]),
                "preferred_features": self.rng.sample(
                    _FEATURE_BANK[categories[0]], self.rng.randint(2, 4)
                ),
                "use_case": self.rng.choice(_USE_CASES),
            }

        # Build expected output: sort catalog by relevance heuristic
        scored = []
        for p in catalog:
            score = p["rating"] * 10
            if "max_price" in preferences and p["price"] <= preferences["max_price"]:
                score += 20
            if "min_rating" in preferences and p["rating"] >= preferences["min_rating"]:
                score += 15
            if "preferred_features" in preferences:
                matching = sum(1 for f in preferences["preferred_features"] if f in p["features"])
                score += matching * 10
            scored.append((p["product_id"], score))
        scored.sort(key=lambda x: -x[1])
        ranked_ids = [s[0] for s in scored[:5]]

        return Task(
            task_id=self._next_id(),
            task_type="product_recommendation",
            difficulty=difficulty,
            input_data={"preferences": preferences, "catalog": catalog},
            expected_output={
                "recommended_products": ranked_ids,
                "reasoning": f"Products ranked by relevance to preferences: rating, price, features.",
            },
            metadata={"num_candidates": len(catalog)},
        )

    # ----- Product Comparison -----

    def _generate_product_comparison(self, difficulty: str) -> Task:
        category = self.rng.choice(CATEGORIES)
        if difficulty == "easy":
            n_products = 2
        elif difficulty == "medium":
            n_products = 3
        else:
            n_products = 4

        products = self.catalog.get_random_products(n_products, category)
        product_dicts = [p.to_dict() for p in products]

        # Winner heuristic: best value (rating / normalized_price)
        max_price = max(p.price for p in products)
        best = max(products, key=lambda p: p.rating / (p.price / max_price + 0.1))

        comparison = {}
        for p in products:
            comparison[p.product_id] = {
                "name": p.name,
                "price": p.price,
                "rating": p.rating,
                "features": p.features,
            }

        return Task(
            task_id=self._next_id(),
            task_type="product_comparison",
            difficulty=difficulty,
            input_data={"products": product_dicts},
            expected_output={
                "comparison": comparison,
                "winner": best.product_id,
                "reasoning": f"{best.name} offers the best value with a {best.rating} rating at ${best.price}.",
            },
            metadata={"category": category, "num_products": n_products},
        )

    # ----- Review Synthesis -----

    def _generate_review_synthesis(self, difficulty: str) -> Task:
        category = self.rng.choice(CATEGORIES)
        product = self.catalog.get_random_products(1, category)[0]

        if difficulty == "easy":
            n_reviews = 3
        elif difficulty == "medium":
            n_reviews = 7
        else:
            n_reviews = 12

        reviews = self.review_gen.generate_reviews(product, n_reviews)
        review_dicts = [r.to_dict() for r in reviews]

        avg_rating = sum(r.rating for r in reviews) / len(reviews)
        sentiments = [r.sentiment for r in reviews]
        pos_count = sentiments.count("positive")
        neg_count = sentiments.count("negative")
        mix_count = sentiments.count("mixed")

        if pos_count > neg_count and pos_count > mix_count:
            overall_sentiment = "positive"
        elif neg_count > pos_count:
            overall_sentiment = "negative"
        else:
            overall_sentiment = "mixed"

        key_themes = list(set(
            r.text.split(".")[0].strip() for r in reviews[:3]
        ))

        return Task(
            task_id=self._next_id(),
            task_type="review_synthesis",
            difficulty=difficulty,
            input_data={"product": product.to_dict(), "reviews": review_dicts},
            expected_output={
                "average_rating": round(avg_rating, 1),
                "overall_sentiment": overall_sentiment,
                "key_themes": key_themes,
                "summary": (
                    f"Based on {n_reviews} reviews, the {product.name} receives "
                    f"an average rating of {round(avg_rating, 1)}/5. "
                    f"Overall sentiment is {overall_sentiment} with {pos_count} positive, "
                    f"{mix_count} mixed, and {neg_count} negative reviews."
                ),
            },
            metadata={"num_reviews": n_reviews, "category": category},
        )

    # ----- Price Analysis -----

    def _generate_price_analysis(self, difficulty: str) -> Task:
        category = self.rng.choice(CATEGORIES)
        product = self.catalog.get_random_products(1, category)[0]

        patterns = ["stable", "trending_down", "trending_up", "seasonal", "volatile"]
        if difficulty == "easy":
            pattern = self.rng.choice(["stable", "trending_down", "trending_up"])
            days = 30
        elif difficulty == "medium":
            pattern = self.rng.choice(patterns)
            days = 60
        else:
            pattern = self.rng.choice(patterns)
            days = 90

        history = self.price_gen.generate(product.price, days, pattern)
        prices = [h["price"] for h in history]
        current = prices[-1]
        avg_price = sum(prices) / len(prices)

        if pattern in ("trending_down", "seasonal") and current < avg_price:
            recommendation = "buy_now"
        elif pattern == "trending_up":
            recommendation = "buy_now"
        elif pattern == "volatile" and current < avg_price * 0.95:
            recommendation = "buy_now"
        else:
            recommendation = "wait"

        return Task(
            task_id=self._next_id(),
            task_type="price_analysis",
            difficulty=difficulty,
            input_data={
                "product": product.to_dict(),
                "price_history": history,
            },
            expected_output={
                "current_price": current,
                "average_price": round(avg_price, 2),
                "min_price": round(min(prices), 2),
                "max_price": round(max(prices), 2),
                "trend": pattern,
                "recommendation": recommendation,
                "reasoning": (
                    f"Price trend is {pattern}. Current ${current:.2f} vs average ${avg_price:.2f}. "
                    f"Recommendation: {recommendation}."
                ),
            },
            metadata={"pattern": pattern, "days": days, "category": category},
        )

    # ----- Purchase Decision -----

    def _generate_purchase_decision(self, difficulty: str) -> Task:
        profile = self.profile_gen.generate_profile()
        category = self.rng.choice(profile.preferred_categories)

        if difficulty == "easy":
            n_options = 2
        elif difficulty == "medium":
            n_options = 3
        else:
            n_options = 5

        options = self.catalog.get_random_products(n_options, category)
        option_dicts = [p.to_dict() for p in options]
        profile_dict = profile.to_dict()

        budget_max = profile.budget_range[1]
        in_budget = [p for p in options if p.price <= budget_max]
        if in_budget:
            best = max(in_budget, key=lambda p: p.rating)
        else:
            best = min(options, key=lambda p: p.price)

        return Task(
            task_id=self._next_id(),
            task_type="purchase_decision",
            difficulty=difficulty,
            input_data={"user_profile": profile_dict, "options": option_dicts},
            expected_output={
                "decision": best.product_id,
                "justification": (
                    f"Selected {best.name} (${best.price}, {best.rating} stars) "
                    f"as best match for budget ${budget_max} and preferences."
                ),
                "budget_fit": best.price <= budget_max,
            },
            metadata={"category": category, "num_options": n_options},
        )

    # ----- Attribute Extraction -----

    def _generate_attribute_extraction(self, difficulty: str) -> Task:
        category = self.rng.choice(CATEGORIES)
        product = self.catalog.get_random_products(1, category)[0]

        all_attributes = {
            "name": product.name,
            "brand": product.brand,
            "category": product.category,
            "price": product.price,
            "features": product.features,
        }

        if difficulty == "easy":
            # Extract just brand and category from description
            expected_keys = ["brand", "category"]
            description = product.description
        elif difficulty == "medium":
            # Extract brand, category, and key features
            expected_keys = ["brand", "category", "features"]
            description = product.description + f" Key features include {', '.join(product.features[:3])}."
        else:
            # Extract all from a longer, more complex description
            expected_keys = ["brand", "category", "features", "price"]
            extra_features = ", ".join(product.features)
            description = (
                f"{product.description} "
                f"Priced at ${product.price}, this {product.brand} product features: {extra_features}. "
                f"It belongs to the {product.category} category and is suitable for "
                f"{self.rng.choice(_USE_CASES)}."
            )

        expected = {k: all_attributes[k] for k in expected_keys}

        return Task(
            task_id=self._next_id(),
            task_type="attribute_extraction",
            difficulty=difficulty,
            input_data={"description": description},
            expected_output={"attributes": expected},
            metadata={"category": category, "num_attributes": len(expected_keys)},
        )

    # ----- Query Understanding -----

    def _generate_query_understanding(self, difficulty: str) -> Task:
        category = self.rng.choice(CATEGORIES)
        brands = _BRAND_BANK[category]
        product_types = [
            t.split("{brand} ")[-1].split(" {")[0].lower()
            for t in _PRODUCT_TEMPLATES[category][:5]
        ]
        product_type = self.rng.choice(product_types)
        feature = self.rng.choice(_FEATURE_BANK[category])
        use_case = self.rng.choice(_USE_CASES)
        max_price = self.rng.choice([25, 50, 100, 200, 500])
        brand = self.rng.choice(brands)
        brand2 = self.rng.choice([b for b in brands if b != brand])

        if difficulty == "easy":
            templates_pool = _QUERY_TEMPLATES[:4]
        elif difficulty == "medium":
            templates_pool = _QUERY_TEMPLATES[:10]
        else:
            templates_pool = _QUERY_TEMPLATES

        template = self.rng.choice(templates_pool)
        query = template.format(
            category=category.lower(),
            product_type=product_type,
            feature=feature.lower(),
            use_case=use_case,
            max_price=max_price,
            requirement="has good reviews",
            brand=brand,
            brand2=brand2,
            year="2025",
        )

        # Parse expected intent
        if "compare" in template or "vs" in template:
            intent = "comparison"
        elif "best" in template or "top" in template or "recommend" in template:
            intent = "recommendation"
        elif "deal" in template or "discount" in template or "cheap" in template:
            intent = "deal_seeking"
        elif "which" in template or "should" in template:
            intent = "purchase_decision"
        else:
            intent = "search"

        filters: dict[str, Any] = {"category": category}
        if "${max_price}" in template or "under" in query:
            filters["max_price"] = max_price
        if "{feature}" in template:
            filters["feature"] = feature
        if "{use_case}" in template:
            filters["use_case"] = use_case
        if "{brand}" in template and "vs" not in template:
            filters["brand"] = brand

        return Task(
            task_id=self._next_id(),
            task_type="query_understanding",
            difficulty=difficulty,
            input_data={"query": query},
            expected_output={
                "intent": intent,
                "filters": filters,
                "product_type": product_type,
            },
            metadata={"category": category},
        )

    # ----- Personalization -----

    def _generate_personalization(self, difficulty: str) -> Task:
        profile = self.profile_gen.generate_profile()
        category = self.rng.choice(profile.preferred_categories)

        if difficulty == "easy":
            n_candidates = 5
        elif difficulty == "medium":
            n_candidates = 10
        else:
            n_candidates = 20

        candidates = self.catalog.get_random_products(n_candidates, category)
        candidate_dicts = [c.to_dict() for c in candidates]
        profile_dict = profile.to_dict()

        # Score candidates based on profile alignment
        scored = []
        for c in candidates:
            score = 0.0
            # Price within budget
            if c.price <= profile.budget_range[1]:
                score += 30
                if c.price >= profile.budget_range[0]:
                    score += 10
            # Rating preference
            min_rating = profile.preferences.get("prefers_reviews_above", 3.5)
            if c.rating >= min_rating:
                score += 20
            # Category match
            if c.category in profile.preferred_categories:
                score += 15
            # Previous brand affinity
            hist_brands = set()
            for pid in profile.purchase_history:
                for p in self.catalog.products:
                    if p.product_id == pid:
                        hist_brands.add(p.brand)
            if c.brand in hist_brands:
                score += 10
            # Rating bonus
            score += c.rating * 3
            scored.append((c.product_id, round(score, 1)))

        scored.sort(key=lambda x: -x[1])
        ranked_ids = [s[0] for s in scored]

        return Task(
            task_id=self._next_id(),
            task_type="personalization",
            difficulty=difficulty,
            input_data={
                "user_profile": profile_dict,
                "candidates": candidate_dicts,
            },
            expected_output={
                "ranked_products": ranked_ids,
                "top_pick": ranked_ids[0],
                "personalization_factors": [
                    "budget_fit", "rating_preference", "category_match", "brand_affinity"
                ],
            },
            metadata={"category": category, "num_candidates": n_candidates},
        )


def generate_all_tasks(seed: int = 42,
                       tasks_per_type: int | dict[str, int] = 150) -> list[Task]:
    """Convenience function to generate all benchmark tasks.

    Args:
        seed: Random seed for reproducibility.
        tasks_per_type: Number of tasks per task type (int or per-type dict).

    Returns:
        List of Task objects.
    """
    generator = TaskGenerator(seed=seed)
    return generator.generate_all(tasks_per_type=tasks_per_type)
