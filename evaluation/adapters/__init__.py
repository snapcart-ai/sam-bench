"""Model adapter registry for SAM-Bench evaluation."""

from evaluation.adapters.base import BaseAdapter
from evaluation.adapters.baseline import BaselineAdapter
from evaluation.adapters.huggingface import HuggingFaceAdapter
from evaluation.adapters.api import APIAdapter

_REGISTRY = {
    "baseline": BaselineAdapter,
    "huggingface": HuggingFaceAdapter,
    "api": APIAdapter,
}


def get_adapter(backend: str, **kwargs) -> BaseAdapter:
    """Create an adapter by backend name.

    Args:
        backend: One of 'baseline', 'huggingface', 'api'.
        **kwargs: Passed to the adapter constructor.

    Returns:
        Initialized adapter instance.

    Raises:
        ValueError: If backend is unknown.
    """
    cls = _REGISTRY.get(backend)
    if cls is None:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown backend '{backend}'. Available: {available}")
    return cls(**kwargs)


__all__ = [
    "BaseAdapter",
    "BaselineAdapter",
    "HuggingFaceAdapter",
    "APIAdapter",
    "get_adapter",
]
