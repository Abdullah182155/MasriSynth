"""Diversity tracking to prevent scenario/pattern imbalance."""

from typing import Dict
from collections import Counter


class DiversityTracker:
    """Tracks distribution of generated prompts to maintain diversity."""

    def __init__(self, max_scenario_ratio: float = 0.15):
        self.max_scenario_ratio = max_scenario_ratio
        self.scenario_counts: Counter = Counter()
        self.region_counts: Counter = Counter()
        self.gender_counts: Counter = Counter()
        self.total_generated: int = 0

    def can_use_scenario(self, scenario: str) -> bool:
        if self.total_generated == 0:
            return True
        current_ratio = self.scenario_counts[scenario] / max(self.total_generated, 1)
        return current_ratio < self.max_scenario_ratio

    def record(self, scenario: str, persona: Dict):
        self.total_generated += 1
        self.scenario_counts[scenario] += 1
        self.region_counts[persona.get("region", "unknown")] += 1
        self.gender_counts[persona.get("gender", "unknown")] += 1

    def get_underrepresented_scenario(self, scenarios: list) -> str:
        if not self.scenario_counts:
            return scenarios[0]
        min_count = float("inf")
        best = scenarios[0]
        for s in scenarios:
            if self.scenario_counts[s] < min_count:
                min_count = self.scenario_counts[s]
                best = s
        return best

    def get_distribution_report(self) -> Dict:
        total = max(self.total_generated, 1)
        return {
            "total": self.total_generated,
            "scenarios": {k: {"count": v, "ratio": round(v / total, 3)}
                          for k, v in self.scenario_counts.most_common()},
            "regions": dict(self.region_counts),
            "genders": dict(self.gender_counts),
        }
