"""Quality scoring system for synthetic speech samples."""

import math
import logging
import re
from typing import Dict, List
from collections import Counter

from src.utils.audio import read_wav, get_duration, compute_rms, compute_snr_estimate

logger = logging.getLogger("ssdp.quality")


class QualityScorer:
    """
    Automated quality scoring for each audio sample.
    Produces a composite score from 6 weighted sub-metrics.
    """

    def __init__(self, config: Dict):
        q_cfg = config.get("quality", {})
        self.weights = q_cfg.get("weights", {
            "duration": 0.15, "silence": 0.20, "alignment": 0.30,
            "repetition": 0.15, "language": 0.10, "snr": 0.10,
        })
        self.thresholds = q_cfg.get("thresholds", {
            "auto_accept": 0.80, "auto_reject": 0.50,
        })
        dur_cfg = q_cfg.get("duration", {})
        self.dur_min = dur_cfg.get("min_sec", 1.0)
        self.dur_max = dur_cfg.get("max_sec", 15.0)
        self.dur_hard_min = dur_cfg.get("hard_min", 0.5)
        self.dur_hard_max = dur_cfg.get("hard_max", 30.0)

        sil_cfg = q_cfg.get("silence", {})
        self.sil_max_ratio = sil_cfg.get("max_ratio", 0.30)
        self.sil_reject_ratio = sil_cfg.get("reject_ratio", 0.60)
        self.sil_energy_thresh = sil_cfg.get("energy_threshold", 0.01)
        self.sil_frame_ms = sil_cfg.get("frame_ms", 30)

    def score_sample(self, audio_path: str, text: str) -> Dict:
        """
        Score a single audio sample against its text.
        Returns breakdown + composite score + decision.
        """
        try:
            samples, sr = read_wav(audio_path)
            duration = len(samples) / sr
        except Exception as e:
            logger.error(f"Cannot read audio {audio_path}: {e}")
            return self._error_result(str(e))

        # Compute sub-scores
        s_dur = self._score_duration(duration)
        s_sil = self._score_silence(samples, sr)
        s_align = self._score_alignment(samples, sr, text)
        s_rep = self._score_repetition(text)
        s_lang = self._score_language(text)
        s_snr = self._score_snr(samples, sr)

        # Weighted composite
        breakdown = {
            "duration": round(s_dur, 3),
            "silence": round(s_sil, 3),
            "alignment": round(s_align, 3),
            "repetition": round(s_rep, 3),
            "language": round(s_lang, 3),
            "snr": round(s_snr, 3),
        }

        composite = sum(
            self.weights.get(k, 0) * v for k, v in breakdown.items()
        )
        composite = round(composite, 3)

        # Decision
        if composite >= self.thresholds["auto_accept"]:
            decision = "accepted"
        elif composite < self.thresholds["auto_reject"]:
            decision = "rejected"
        else:
            decision = "pending"  # Needs human review

        return {
            "quality_score": composite,
            "quality_breakdown": breakdown,
            "review_status": decision,
            "duration_sec": round(duration, 2),
        }

    def _score_duration(self, duration: float) -> float:
        """Score based on duration validity. 1.0 if in ideal range."""
        if duration < self.dur_hard_min or duration > self.dur_hard_max:
            return 0.0
        if self.dur_min <= duration <= self.dur_max:
            return 1.0
        # Linear decay outside ideal range
        if duration < self.dur_min:
            return max(0.0, (duration - self.dur_hard_min) / (self.dur_min - self.dur_hard_min))
        else:
            return max(0.0, (self.dur_hard_max - duration) / (self.dur_hard_max - self.dur_max))

    def _score_silence(self, samples: list, sr: int) -> float:
        """Score based on silence ratio using energy-based VAD."""
        frame_size = int(sr * self.sil_frame_ms / 1000)
        if len(samples) < frame_size:
            return 0.5

        total_frames = 0
        silent_frames = 0

        for i in range(0, len(samples) - frame_size, frame_size):
            frame = samples[i:i + frame_size]
            rms = compute_rms(frame)
            total_frames += 1
            if rms < self.sil_energy_thresh:
                silent_frames += 1

        if total_frames == 0:
            return 0.5

        silence_ratio = silent_frames / total_frames

        if silence_ratio > self.sil_reject_ratio:
            return 0.0
        if silence_ratio <= self.sil_max_ratio:
            return 1.0
        # Linear decay
        return 1.0 - (silence_ratio - self.sil_max_ratio) / (self.sil_reject_ratio - self.sil_max_ratio)

    def _score_alignment(self, samples: list, sr: int, text: str) -> float:
        """
        Heuristic text-audio alignment score.
        Compares expected duration (from text length) with actual duration.
        Also checks if audio has speech-like energy patterns.
        """
        duration = len(samples) / sr

        # Expected duration: Arabic spoken at ~4-6 chars/sec
        char_count = len(text.replace(" ", ""))
        expected_min = char_count / 6.0
        expected_max = char_count / 3.0

        # Duration alignment score
        if expected_min <= duration <= expected_max:
            dur_align = 1.0
        elif duration < expected_min:
            ratio = duration / max(expected_min, 0.1)
            dur_align = max(0.0, ratio)
        else:
            ratio = expected_max / max(duration, 0.1)
            dur_align = max(0.0, ratio)

        # Energy variation score (speech should have varying energy)
        frame_size = int(sr * 0.03)
        energies = []
        for i in range(0, len(samples) - frame_size, frame_size):
            energies.append(compute_rms(samples[i:i + frame_size]))

        if len(energies) < 3:
            energy_var_score = 0.5
        else:
            mean_e = sum(energies) / len(energies)
            if mean_e < 1e-10:
                energy_var_score = 0.0
            else:
                variance = sum((e - mean_e) ** 2 for e in energies) / len(energies)
                cv = math.sqrt(variance) / mean_e  # Coefficient of variation
                # Speech typically has CV of 0.5-1.5
                if 0.3 <= cv <= 2.0:
                    energy_var_score = 1.0
                elif cv < 0.3:
                    energy_var_score = cv / 0.3
                else:
                    energy_var_score = max(0.0, 1.0 - (cv - 2.0) / 2.0)

        return 0.6 * dur_align + 0.4 * energy_var_score

    def _score_repetition(self, text: str) -> float:
        """Score based on n-gram repetition in text. Penalizes repeated phrases."""
        words = text.split()
        if len(words) < 4:
            return 1.0  # Too short to have meaningful repetition

        # Check 3-gram repetitions
        trigrams = []
        for i in range(len(words) - 2):
            trigrams.append(" ".join(words[i:i + 3]))

        if not trigrams:
            return 1.0

        counts = Counter(trigrams)
        max_count = max(counts.values())

        if max_count == 1:
            return 1.0
        elif max_count == 2:
            return 0.7
        elif max_count == 3:
            return 0.4
        else:
            return 0.1

    def _score_language(self, text: str) -> float:
        """
        Check if text is primarily Arabic.
        Allows some English (code-switching) but penalizes non-Arabic majority.
        """
        if not text.strip():
            return 0.0

        arabic_chars = len(re.findall(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]', text))
        latin_chars = len(re.findall(r'[a-zA-Z]', text))
        total_alpha = arabic_chars + latin_chars

        if total_alpha == 0:
            return 0.5

        arabic_ratio = arabic_chars / total_alpha

        if arabic_ratio >= 0.7:
            return 1.0
        elif arabic_ratio >= 0.4:
            return 0.5 + (arabic_ratio - 0.4) / 0.3 * 0.5
        else:
            return arabic_ratio

    def _score_snr(self, samples: list, sr: int) -> float:
        """Score based on estimated SNR."""
        snr = compute_snr_estimate(samples, sr)
        if snr >= 20:
            return 1.0
        elif snr >= 5:
            return (snr - 5) / 15.0
        else:
            return 0.0

    def _error_result(self, error_msg: str) -> Dict:
        """Return a zero-score result for errored samples."""
        return {
            "quality_score": 0.0,
            "quality_breakdown": {k: 0.0 for k in self.weights},
            "review_status": "rejected",
            "duration_sec": 0.0,
            "error": error_msg,
        }
