"""Audio augmentation pipeline — noise, reverb, speed, pitch, effects."""

import os
import math
import random
import logging
from typing import Dict, List, Tuple

from src.utils.audio import read_wav, write_wav, compute_rms

logger = logging.getLogger("ssdp.augmentation")


class AugmentationPipeline:
    """Applies realistic audio augmentations to bridge synthetic-to-real gap."""

    def __init__(self, config: Dict):
        aug_cfg = config.get("augmentation", {})
        self.enabled = aug_cfg.get("enabled", True)
        self.noise_prob = aug_cfg.get("noise_probability", 0.40)
        self.reverb_prob = aug_cfg.get("reverb_probability", 0.30)
        self.telephone_prob = aug_cfg.get("telephone_probability", 0.15)
        self.speed_prob = aug_cfg.get("speed_probability", 0.35)
        self.pitch_prob = aug_cfg.get("pitch_probability", 0.30)
        self.volume_prob = aug_cfg.get("volume_probability", 0.50)
        self.clipping_prob = aug_cfg.get("clipping_probability", 0.10)
        self.speed_range = aug_cfg.get("speed_range", [0.85, 1.25])
        self.pitch_range = aug_cfg.get("pitch_semitone_range", [-2, 3])
        self.volume_range = aug_cfg.get("volume_db_range", [-6, 3])
        self.snr_range = aug_cfg.get("snr_range", [10, 25])
        self.output_dir = config.get("storage", {}).get("audio_aug_dir", "data/audio/augmented")
        os.makedirs(self.output_dir, exist_ok=True)

    def augment(self, sample_id: str, input_path: str, sample_rate: int = 16000) -> Dict:
        """Apply random augmentations to an audio file."""
        if not self.enabled:
            return {"audio_path": input_path, "augmentations": []}

        samples, sr = read_wav(input_path)
        applied = []

        # Speed change
        if random.random() < self.speed_prob:
            factor = random.uniform(*self.speed_range)
            samples = self._change_speed(samples, factor)
            applied.append(f"speed_{factor:.2f}")

        # Pitch shift (simplified)
        if random.random() < self.pitch_prob:
            semitones = random.uniform(*self.pitch_range)
            samples = self._shift_pitch(samples, semitones, sr)
            applied.append(f"pitch_{semitones:+.1f}st")

        # Volume change
        if random.random() < self.volume_prob:
            db = random.uniform(*self.volume_range)
            samples = self._change_volume(samples, db)
            applied.append(f"volume_{db:+.1f}dB")

        # Add noise
        if random.random() < self.noise_prob:
            snr = random.uniform(*self.snr_range)
            samples = self._add_noise(samples, snr)
            applied.append(f"noise_snr{snr:.0f}")

        # Simple reverb
        if random.random() < self.reverb_prob:
            room = random.choice(["small", "medium", "large"])
            samples = self._add_reverb(samples, sr, room)
            applied.append(f"reverb_{room}")

        # Telephone filter
        if random.random() < self.telephone_prob:
            samples = self._telephone_filter(samples, sr)
            applied.append("telephone")

        # Soft clipping
        if random.random() < self.clipping_prob:
            samples = self._soft_clip(samples, 0.85)
            applied.append("clipped")

        output_path = os.path.join(self.output_dir, f"{sample_id}.wav")
        write_wav(output_path, samples, sr)

        return {
            "audio_path": output_path,
            "augmentations": applied,
        }

    def _change_speed(self, samples: list, factor: float) -> list:
        """Change speed via resampling (stretches/compresses time)."""
        new_len = int(len(samples) / factor)
        result = []
        for i in range(new_len):
            src = i * factor
            idx = int(src)
            frac = src - idx
            if idx + 1 < len(samples):
                val = samples[idx] * (1 - frac) + samples[idx + 1] * frac
            elif idx < len(samples):
                val = samples[idx]
            else:
                break
            result.append(val)
        return result

    def _shift_pitch(self, samples: list, semitones: float, sr: int) -> list:
        """Simplified pitch shift by resampling then time-stretching back."""
        ratio = 2.0 ** (semitones / 12.0)
        # Resample
        resampled = self._change_speed(samples, ratio)
        # Time-stretch back to original length
        target_len = len(samples)
        if len(resampled) == 0:
            return samples
        stretched = []
        for i in range(target_len):
            src = i * len(resampled) / target_len
            idx = int(src)
            frac = src - idx
            if idx + 1 < len(resampled):
                val = resampled[idx] * (1 - frac) + resampled[idx + 1] * frac
            elif idx < len(resampled):
                val = resampled[idx]
            else:
                val = 0.0
            stretched.append(val)
        return stretched

    def _change_volume(self, samples: list, db: float) -> list:
        """Apply gain in decibels."""
        factor = 10.0 ** (db / 20.0)
        return [s * factor for s in samples]

    def _add_noise(self, samples: list, target_snr_db: float) -> list:
        """Add Gaussian white noise at specified SNR."""
        signal_rms = compute_rms(samples)
        if signal_rms < 1e-10:
            return samples
        noise_rms = signal_rms / (10.0 ** (target_snr_db / 20.0))
        noisy = [s + random.gauss(0, noise_rms) for s in samples]
        return noisy

    def _add_reverb(self, samples: list, sr: int, room_size: str) -> list:
        """Simple convolution reverb using exponential decay impulse response."""
        decay_map = {"small": 0.15, "medium": 0.35, "large": 0.6}
        decay_time = decay_map.get(room_size, 0.3)
        ir_len = int(decay_time * sr)

        # Generate impulse response
        ir = []
        for i in range(ir_len):
            t = i / sr
            val = math.exp(-3.0 * t / decay_time) * random.uniform(-0.3, 0.3)
            ir.append(val)
        ir[0] = 1.0  # Direct sound

        # Convolve (simplified - only partial for performance)
        n = len(samples)
        result = [0.0] * n
        conv_len = min(ir_len, 2000)  # Limit for speed

        for i in range(n):
            val = 0.0
            for j in range(min(conv_len, i + 1)):
                val += samples[i - j] * ir[j]
            result[i] = val

        # Normalize
        max_val = max(abs(v) for v in result) if result else 1.0
        if max_val > 0:
            result = [v / max_val * 0.9 for v in result]

        # Mix wet/dry
        mix = 0.3
        mixed = [samples[i] * (1 - mix) + result[i] * mix for i in range(n)]
        return mixed

    def _telephone_filter(self, samples: list, sr: int) -> list:
        """Simple bandpass filter simulating telephone audio (300-3400Hz)."""
        # Simple moving average as low-pass, then high-pass via subtraction
        # This is a rough approximation
        n = len(samples)
        if n < 10:
            return samples

        # Low-pass at ~3400Hz
        lp_window = max(1, int(sr / 3400 / 2))
        low_passed = []
        for i in range(n):
            start = max(0, i - lp_window)
            end = min(n, i + lp_window + 1)
            low_passed.append(sum(samples[start:end]) / (end - start))

        # High-pass at ~300Hz (subtract very smoothed version)
        hp_window = max(1, int(sr / 300 / 2))
        result = []
        for i in range(n):
            start = max(0, i - hp_window)
            end = min(n, i + hp_window + 1)
            smooth = sum(low_passed[start:end]) / (end - start)
            result.append(low_passed[i] - smooth * 0.5)

        # Add slight distortion
        result = [max(-0.8, min(0.8, v * 1.2)) for v in result]
        return result

    def _soft_clip(self, samples: list, threshold: float) -> list:
        """Soft-clip audio above threshold for slight distortion."""
        result = []
        for s in samples:
            if abs(s) > threshold:
                sign = 1 if s > 0 else -1
                excess = abs(s) - threshold
                s = sign * (threshold + math.tanh(excess * 3) * (1 - threshold))
            result.append(s)
        return result
