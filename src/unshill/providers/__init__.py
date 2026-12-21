"""Pluggable policy-compliant data providers (Hacker News Algolia, official RFR archives, Reddit OAuth2)."""

from .base import CommunityProvider, ProviderError, extract_domains
from .hackernews import HackerNewsAlgoliaProvider
from .reddit_oauth import OfficialRedditOAuthProvider
from .rfr_archive import RFRArchiveProvider

LocalArchiveProvider = RFRArchiveProvider

__all__ = [
    "CommunityProvider",
    "HackerNewsAlgoliaProvider",
    "LocalArchiveProvider",
    "OfficialRedditOAuthProvider",
    "ProviderError",
    "RFRArchiveProvider",
    "extract_domains",
]
