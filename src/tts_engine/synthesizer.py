"""TTS Synthesizer — generates REAL speech audio from Egyptian Arabic text."""

import os
import asyncio
import random
import logging
import subprocess
from typing import Dict

from .voice_manager import VoiceManager
from src.utils.audio import write_wav, get_duration

logger = logging.getLogger("ssdp.tts")

# Edge-TTS Arabic voices (real Microsoft voices)
EDGE_VOICES = {
    "eg_male_young": "ar-EG-ShakirNeural",
    "eg_male_mid": "ar-EG-ShakirNeural",
    "eg_male_old": "ar-EG-ShakirNeural",
    "eg_female_young": "ar-EG-SalmaNeural",
    "eg_female_mid": "ar-EG-SalmaNeural",
    "eg_female_old": "ar-EG-SalmaNeural",
    "default": "ar-EG-ShakirNeural",
}


def _get_ffmpeg_path():
    """Get ffmpeg path — prefer imageio-ffmpeg bundled version."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"  # Fall back to system ffmpeg


class TTSSynthesizer:
    """
    Multi-engine TTS synthesizer with voice diversity.
    Supports: edge-tts (Microsoft, real Arabic voices), gTTS, simulation.
    """

    def __init__(self, config: Dict):
        tts_cfg = config.get("tts_engine", {})
        self.primary_engine = tts_cfg.get("primary", "edge")
        self.fallback_engine = tts_cfg.get("fallback", "gtts")
        self.sample_rate = tts_cfg.get("sample_rate", 16000)
        self.output_dir = config.get("storage", {}).get("audio_raw_dir", "data/audio/raw")
        os.makedirs(self.output_dir, exist_ok=True)

        self.voice_manager = VoiceManager()
        self.ffmpeg_path = _get_ffmpeg_path()
        self._stats = {"synthesized": 0, "failed": 0, "engines_used": {}}

    def synthesize(self, sample_id: str, text: str) -> Dict:
        """Synthesize speech for given text. Tries primary engine, falls back if needed."""
        voice = self.voice_manager.select_voice()
        output_path = os.path.join(self.output_dir, f"{sample_id}.wav")

        # Try primary engine
        engine_used = self.primary_engine
        success = self._run_engine(engine_used, text, output_path, voice)

        # Fallback
        if not success and self.fallback_engine != self.primary_engine:
            logger.warning(f"Primary engine failed for {sample_id}, trying fallback")
            engine_used = self.fallback_engine
            success = self._run_engine(engine_used, text, output_path, voice)

        if not success:
            self._stats["failed"] += 1
            return {"success": False, "error": "All TTS engines failed"}

        duration = get_duration(output_path)
        self._stats["synthesized"] += 1
        self._stats["engines_used"][engine_used] = self._stats["engines_used"].get(engine_used, 0) + 1

        return {
            "success": True,
            "audio_path": output_path,
            "duration_sec": round(duration, 2),
            "voice_id": voice["id"],
            "tts_engine": engine_used,
            "sample_rate": self.sample_rate,
        }

    def _run_engine(self, engine: str, text: str, output_path: str, voice: Dict) -> bool:
        """Run a specific TTS engine."""
        try:
            if engine == "edge":
                return self._synthesize_edge(text, output_path, voice)
            elif engine == "gtts":
                return self._synthesize_gtts(text, output_path, voice)
            elif engine == "simulation":
                return self._synthesize_simulation(text, output_path, voice)
            else:
                logger.error(f"Unknown TTS engine: {engine}")
                return False
        except Exception as e:
            logger.error(f"TTS engine '{engine}' error: {e}")
            return False

    def _synthesize_edge(self, text: str, output_path: str, voice: Dict) -> bool:
        """Synthesize using Microsoft Edge TTS (free, high-quality Arabic voices)."""
        try:
            import edge_tts

            # Map voice ID to Edge TTS voice name
            voice_name = EDGE_VOICES.get(voice.get("id", "default"), "ar-EG-ShakirNeural")

            # Apply speed variation from voice config
            speed_factor = voice.get("speed_factor", 1.0)
            rate_str = ""
            if speed_factor != 1.0:
                pct = int((speed_factor - 1.0) * 100)
                rate_str = f"{pct:+d}%"

            # Edge-tts outputs MP3, save to temp then convert
            mp3_path = output_path.replace(".wav", ".mp3")

            # Run async edge-tts in sync context
            async def _generate():
                communicate = edge_tts.Communicate(text, voice_name, rate=rate_str if rate_str else "+0%")
                await communicate.save(mp3_path)

            # Use asyncio
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        pool.submit(asyncio.run, _generate()).result()
                else:
                    loop.run_until_complete(_generate())
            except RuntimeError:
                asyncio.run(_generate())

            if not os.path.exists(mp3_path):
                return False

            # Convert MP3 to WAV 16kHz mono using ffmpeg
            success = self._convert_to_wav(mp3_path, output_path)

            # Cleanup MP3
            if os.path.exists(mp3_path):
                os.remove(mp3_path)

            return success
        except Exception as e:
            logger.error(f"Edge-TTS error: {e}")
            return False

    def _synthesize_gtts(self, text: str, output_path: str, voice: Dict) -> bool:
        """Synthesize using Google TTS (free, supports Arabic)."""
        try:
            from gtts import gTTS

            mp3_path = output_path.replace(".wav", ".mp3")
            tts = gTTS(text=text, lang="ar", slow=False)
            tts.save(mp3_path)

            success = self._convert_to_wav(mp3_path, output_path)

            if os.path.exists(mp3_path):
                os.remove(mp3_path)

            return success
        except Exception as e:
            logger.error(f"gTTS error: {e}")
            return False

    def _convert_to_wav(self, input_path: str, output_path: str) -> bool:
        """Convert audio file to 16kHz mono WAV using ffmpeg."""
        try:
            cmd = [
                self.ffmpeg_path,
                "-y",           # Overwrite
                "-i", input_path,
                "-ar", str(self.sample_rate),
                "-ac", "1",     # Mono
                "-acodec", "pcm_s16le",
                output_path,
            ]
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=30,
            )
            return os.path.exists(output_path) and os.path.getsize(output_path) > 100
        except Exception as e:
            logger.error(f"FFmpeg conversion error: {e}")
            return False

    def _synthesize_simulation(self, text: str, output_path: str, voice: Dict) -> bool:
        """Generate simulated speech audio for offline/testing (fallback only)."""
        import math

        char_count = len(text.replace(" ", ""))
        base_duration = max(1.0, char_count / random.uniform(3.5, 5.0))
        speed = voice.get("speed_factor", 1.0)
        duration = base_duration / speed
        pitch_offset = voice.get("pitch_offset", 0)
        base_freq = 150 + (pitch_offset * 20)

        n_samples = int(duration * self.sample_rate)
        samples = []

        # Create syllable-like segments
        i = 0
        while i < n_samples:
            syl_len = int(random.uniform(0.08, 0.15) * self.sample_rate)
            freq = base_freq * random.uniform(0.85, 1.15)
            amplitude = random.uniform(0.15, 0.55)

            for j in range(min(syl_len, n_samples - i)):
                t = j / self.sample_rate
                val = amplitude * (
                    0.6 * math.sin(2 * math.pi * freq * t) +
                    0.25 * math.sin(2 * math.pi * freq * 2 * t) +
                    0.05 * random.uniform(-1, 1)
                )
                env_pos = j / syl_len
                if env_pos < 0.1:
                    val *= env_pos / 0.1
                elif env_pos > 0.8:
                    val *= (1.0 - env_pos) / 0.2
                samples.append(val)
                i += 1

            pause_len = int(random.uniform(0.02, 0.15) * self.sample_rate)
            for _ in range(min(pause_len, n_samples - i)):
                samples.append(random.uniform(-0.003, 0.003))
                i += 1

        write_wav(output_path, samples[:n_samples], self.sample_rate)
        return True

    def get_stats(self) -> Dict:
        return {
            **self._stats,
            "voice_distribution": self.voice_manager.get_distribution(),
        }
