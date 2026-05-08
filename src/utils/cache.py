"""Hash-based caching to avoid regenerating duplicate content."""

import hashlib
import json
import os
from typing import Optional, Set


class TextCache:
    """
    SHA-256 hash cache for text prompts.
    Prevents duplicate TTS synthesis for identical texts.
    """

    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = cache_dir
        self.cache_file = os.path.join(cache_dir, "text_hashes.json")
        os.makedirs(cache_dir, exist_ok=True)
        self._hashes: Set[str] = self._load()

    def _load(self) -> Set[str]:
        """Load existing hashes from disk."""
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "r", encoding="utf-8") as f:
                return set(json.load(f))
        return set()

    def _save(self):
        """Persist hashes to disk."""
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(list(self._hashes), f)

    @staticmethod
    def hash_text(text: str) -> str:
        """Generate SHA-256 hash of normalized text."""
        normalized = text.strip()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def exists(self, text: str) -> bool:
        """Check if text has already been processed."""
        return self.hash_text(text) in self._hashes

    def add(self, text: str) -> str:
        """Add text to cache. Returns the hash."""
        h = self.hash_text(text)
        self._hashes.add(h)
        self._save()
        return h

    def size(self) -> int:
        return len(self._hashes)


class JaccardDedup:
    """Detects near-duplicate texts using Jaccard similarity on word sets."""

    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        self._corpus: list = []

    def _tokenize(self, text: str) -> Set[str]:
        return set(text.strip().split())

    def is_duplicate(self, text: str) -> bool:
        """Check if text is too similar to any existing text in corpus."""
        new_tokens = self._tokenize(text)
        if not new_tokens:
            return True

        for existing in self._corpus:
            existing_tokens = self._tokenize(existing)
            if not existing_tokens:
                continue
            intersection = len(new_tokens & existing_tokens)
            union = len(new_tokens | existing_tokens)
            if union > 0 and (intersection / union) >= self.threshold:
                return True
        return False

    def add(self, text: str):
        """Add text to the corpus for future dedup checks."""
        self._corpus.append(text)

    def size(self) -> int:
        return len(self._corpus)
