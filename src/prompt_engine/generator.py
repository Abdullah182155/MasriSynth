"""Main prompt generator for Egyptian Arabic text."""

import random
import re
import uuid
from typing import List, Dict, Optional

from .templates import (
    SCENARIOS, FILLERS, SPELLING_VARIANTS,
    STANDALONE_UTTERANCES, GrammarContext
)
from .personas import generate_persona
from .diversity import DiversityTracker
from src.utils.cache import TextCache, JaccardDedup


class PromptGenerator:
    """Generates diverse Egyptian Arabic text prompts for TTS synthesis."""

    def __init__(self, config: Dict):
        cfg = config.get("prompt_engine", {})
        self.num_samples = cfg.get("num_samples", 50)
        self.filler_prob = cfg.get("filler_probability", 0.25)
        self.spelling_prob = cfg.get("spelling_variant_probability", 0.30)
        max_ratio = cfg.get("max_scenario_ratio", 0.15)
        dedup_thresh = cfg.get("dedup_jaccard_threshold", 0.85)

        self.tracker = DiversityTracker(max_scenario_ratio=max_ratio)
        self.cache = TextCache(config.get("storage", {}).get("cache_dir", "data/cache"))
        self.dedup = JaccardDedup(threshold=dedup_thresh)
        self.scenarios = list(SCENARIOS.keys())

    def generate_batch(self, count: Optional[int] = None) -> List[Dict]:
        """Generate a batch of diverse text samples."""
        target = count or self.num_samples
        results = []
        max_attempts = target * 3  # Prevent infinite loops
        attempts = 0

        while len(results) < target and attempts < max_attempts:
            attempts += 1
            sample = self._generate_single()
            if sample is None:
                continue

            text = sample["text"]

            # Dedup checks
            if self.cache.exists(text):
                continue
            if self.dedup.is_duplicate(text):
                continue

            # Register
            self.cache.add(text)
            self.dedup.add(text)
            self.tracker.record(sample["scenario"], sample["persona"])
            results.append(sample)

        return results

    def _generate_single(self) -> Optional[Dict]:
        """Generate a single text sample with persona and scenario."""
        persona = generate_persona()
        context = GrammarContext(persona)

        # Pick scenario (prefer underrepresented)
        available = [s for s in self.scenarios if self.tracker.can_use_scenario(s)]
        if not available:
            available = self.scenarios
        scenario = self.tracker.get_underrepresented_scenario(available)

        # Decide generation method
        roll = random.random()
        if roll < 0.15:
            # Use standalone utterance
            template_func = random.choice(STANDALONE_UTTERANCES)
            text = template_func(context)
            scenario = "standalone"
        else:
            # Standard template fill
            templates = SCENARIOS.get(scenario, SCENARIOS["phone_call"])
            template_func = random.choice(templates)
            text = template_func(context)

        # Apply modifications (spelling variants first, then fillers)
        text = self._apply_spelling_variants(text)
        text = self._maybe_add_filler(text)

        sample_id = f"ssdp_{uuid.uuid4().hex[:8]}"

        return {
            "id": sample_id,
            "text": text,
            "scenario": scenario,
            "persona": {
                "region": persona["region"],
                "gender": persona["gender"],
                "age_group": persona["age_group"],
                "occupation": persona["occupation"],
                "formality": persona["formality"],
            },
        }

    def _apply_spelling_variants(self, text: str) -> str:
        """Randomly replace words with Egyptian spelling variants."""
        if random.random() > self.spelling_prob:
            return text
        for word, variants in SPELLING_VARIANTS.items():
            # Only match whole words
            pattern = r'\b' + re.escape(word) + r'\b'
            if re.search(pattern, text):
                text = re.sub(pattern, random.choice(variants), text, count=1)
        return text

    def _maybe_add_filler(self, text: str) -> str:
        """Randomly inject filler/hesitation words at logical boundaries."""
        if random.random() > self.filler_prob:
            return text
            
        filler = random.choice(FILLERS)
        
        # Inject at the beginning
        if random.random() > 0.5:
            return f"{filler}، {text}"
            
        # Or inject after a comma if one exists
        if "،" in text:
            parts = text.split("،", 1)
            return f"{parts[0]}، {filler}، {parts[1].strip()}"
            
        return f"{filler}، {text}"

    def get_stats(self) -> Dict:
        """Return generation statistics."""
        return {
            "cache_size": self.cache.size(),
            "corpus_size": self.dedup.size(),
            "distribution": self.tracker.get_distribution_report(),
        }
