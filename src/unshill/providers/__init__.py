"""Pluggable community data providers (live Reddit API and offline reproducible archives)."""

from .arctic_shift import ArcticShiftArchiveProvider
from .base import CommunityProvider, ProviderError, extract_domains
from .ensembledata import EnsembleDataProvider

RedditAPIProvider = EnsembleDataProvider

__all__ = [
    "ArcticShiftArchiveProvider",
    "CommunityProvider",
    "EnsembleDataProvider",
    "ProviderError",
    "RedditAPIProvider",
    "extract_domains",
]
