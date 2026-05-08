"""Voice manager for TTS diversity and rotation."""

import random
import yaml
import os
from typing import Dict, List, Optional


class VoiceManager:
    """Manages voice selection, rotation, and balance tracking."""

    def __init__(self, voices_config_path: str = "config/voices.yaml"):
        self.voices: List[Dict] = []
        self.rotation_strategy = "balanced"
        self.max_consecutive = 3
        self._usage_counts: Dict[str, int] = {}
        self._last_voice_id: Optional[str] = None
        self._consecutive_count: int = 0
        self._load_config(voices_config_path)

    def _load_config(self, path: str):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            self.voices = cfg.get("voices", [])
            rotation = cfg.get("rotation", {})
            self.rotation_strategy = rotation.get("strategy", "balanced")
            self.max_consecutive = rotation.get("max_consecutive_same", 3)
        else:
            # Default voice if no config
            self.voices = [{"id": "default", "gender": "male", "pitch_offset": 0, "speed_factor": 1.0}]

        for v in self.voices:
            self._usage_counts[v["id"]] = 0

    def select_voice(self) -> Dict:
        """Select next voice based on rotation strategy."""
        if self.rotation_strategy == "balanced":
            return self._select_balanced()
        elif self.rotation_strategy == "random":
            return self._select_random()
        else:
            return self._select_sequential()

    def _select_balanced(self) -> Dict:
        """Select the least-used voice, avoiding too many consecutive same voice."""
        min_count = min(self._usage_counts.values()) if self._usage_counts else 0
        candidates = [v for v in self.voices if self._usage_counts.get(v["id"], 0) == min_count]

        # Avoid consecutive same voice
        if self._consecutive_count >= self.max_consecutive and len(candidates) > 1:
            candidates = [v for v in candidates if v["id"] != self._last_voice_id]

        if not candidates:
            candidates = self.voices

        voice = random.choice(candidates)
        self._record(voice["id"])
        return voice

    def _select_random(self) -> Dict:
        voice = random.choice(self.voices)
        self._record(voice["id"])
        return voice

    def _select_sequential(self) -> Dict:
        total = sum(self._usage_counts.values())
        idx = total % len(self.voices)
        voice = self.voices[idx]
        self._record(voice["id"])
        return voice

    def _record(self, voice_id: str):
        self._usage_counts[voice_id] = self._usage_counts.get(voice_id, 0) + 1
        if voice_id == self._last_voice_id:
            self._consecutive_count += 1
        else:
            self._consecutive_count = 1
        self._last_voice_id = voice_id

    def get_distribution(self) -> Dict:
        total = max(sum(self._usage_counts.values()), 1)
        return {vid: {"count": c, "ratio": round(c / total, 3)}
                for vid, c in self._usage_counts.items()}
