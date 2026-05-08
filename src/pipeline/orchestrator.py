"""Main pipeline orchestrator — runs all stages end-to-end."""

import os
import uuid
import yaml
import time
import logging
import random
from typing import Dict, Optional

from src.prompt_engine.generator import PromptGenerator
from src.prompt_engine.llm_refiner import LLMRefiner
from src.tts_engine.synthesizer import TTSSynthesizer
from src.augmentation.pipeline import AugmentationPipeline
from src.quality.scorer import QualityScorer
from src.export.exporter import DatasetExporter
from src.utils.db import SSDPDatabase

logger = logging.getLogger("ssdp.pipeline")


class PipelineOrchestrator:
    """
    Orchestrates the full SSDP pipeline:
    1. Generate text prompts
    2. Synthesize speech (TTS)
    3. Augment audio
    4. Score quality
    5. Auto-accept/reject/flag for review
    """

    def __init__(self, config_path: str = "config/settings.yaml"):
        self.config = self._load_config(config_path)
        self.run_id = uuid.uuid4().hex[:12]

        # Init storage
        storage = self.config.get("storage", {})
        for dir_key in ["texts_dir", "audio_raw_dir", "audio_aug_dir",
                        "logs_dir", "exports_dir", "cache_dir"]:
            os.makedirs(storage.get(dir_key, f"data/{dir_key}"), exist_ok=True)
        os.makedirs(os.path.dirname(storage.get("metadata_db", "data/metadata/ssdp.db")), exist_ok=True)

        # Init components
        self.db = SSDPDatabase(storage.get("metadata_db", "data/metadata/ssdp.db"))
        self.prompt_gen = PromptGenerator(self.config)
        self.llm_refiner = LLMRefiner(self.config)
        self.tts = TTSSynthesizer(self.config)
        self.augmenter = AugmentationPipeline(self.config)
        self.scorer = QualityScorer(self.config)
        self.exporter = DatasetExporter(self.config)

        # Reliability config
        rel_cfg = self.config.get("reliability", {})
        self.max_retries = rel_cfg.get("max_retries", 3)
        self.retry_backoff = rel_cfg.get("retry_backoff", [2, 5, 15])
        self.checkpoint_enabled = rel_cfg.get("checkpoint_enabled", True)

        # Pipeline config
        pipe_cfg = self.config.get("pipeline", {})
        self.batch_size = pipe_cfg.get("batch_size", 10)

    def _load_config(self, path: str) -> Dict:
        """Load YAML configuration."""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        logger.warning(f"Config not found at {path}, using defaults")
        return {}

    def run(self, num_samples: Optional[int] = None) -> Dict:
        """Run the full pipeline end-to-end."""
        start_time = time.time()
        target = num_samples or self.config.get("prompt_engine", {}).get("num_samples", 50)

        logger.info(f"{'='*60}")
        logger.info(f"SSDP Pipeline Run: {self.run_id}")
        logger.info(f"Target samples: {target}")
        logger.info(f"{'='*60}")

        self.db.start_run(self.run_id, self.config)

        # --- Stage 1: Generate Texts ---
        logger.info("\n📝 Stage 1: Generating Egyptian Arabic prompts...")
        texts = self._stage_generate_texts(target)
        logger.info(f"   Generated {len(texts)} unique texts")

        # --- Stage 1.5: LLM Refinement (if enabled) ---
        if self.llm_refiner.enabled:
            logger.info("\n🧠 Stage 1.5: Refining prompts with Gemini Flash...")
            texts = self.llm_refiner.refine_batch(texts)
            # Update DB with refined text
            for sample in texts:
                updates = {"text": sample["text"]}
                if "text_original" in sample:
                    updates["text_normalized"] = sample["text"].replace("\u061f", "").replace("!", "").strip()
                self.db.update_sample(sample["id"], updates)
            logger.info(f"   Refinement stats: {self.llm_refiner.get_stats()}")

        # --- Stage 2: Synthesize Speech ---
        logger.info("\n🔊 Stage 2: Synthesizing speech...")
        self._stage_synthesize(texts)

        # --- Stage 3: Augment Audio ---
        logger.info("\n🎛️  Stage 3: Augmenting audio...")
        self._stage_augment()

        # --- Stage 4: Quality Scoring ---
        logger.info("\n📊 Stage 4: Scoring quality...")
        self._stage_score_quality()

        # --- Stage 5: Intentional Bad Samples ---
        logger.info("\n🧪 Stage 5: Injecting test bad samples...")
        self._inject_bad_samples(count=5)

        # --- Stage 6: Export ---
        logger.info("\n📦 Stage 6: Exporting dataset...")
        export_stats = self.exporter.export(self.db, self.run_id)

        # --- Summary ---
        elapsed = round(time.time() - start_time, 1)
        stats = self.db.get_stats()
        stats["elapsed_seconds"] = elapsed
        stats["export"] = export_stats
        self.db.complete_run(self.run_id, stats)

        self._print_summary(stats)
        return stats

    def _stage_generate_texts(self, count: int):
        """Stage 1: Generate diverse text prompts."""
        samples = self.prompt_gen.generate_batch(count)

        for sample in samples:
            self.db.insert_sample({
                "id": sample["id"],
                "text": sample["text"],
                "text_normalized": sample["text"].replace("؟", "").replace("!", "").strip(),
                "scenario": sample["scenario"],
                "persona_json": sample["persona"],
                "stage": "text_generated",
            })

        if self.checkpoint_enabled:
            self.db.save_checkpoint("text_generation", self.run_id,
                                    samples[-1]["id"] if samples else "", len(samples))
        return samples

    def _stage_synthesize(self, texts):
        """Stage 2: Synthesize speech for each text."""
        for i, sample in enumerate(texts):
            sid = sample["id"]
            text = sample["text"]

            result = self._synthesize_with_retry(sid, text)

            if result["success"]:
                self.db.update_sample(sid, {
                    "audio_path_raw": result["audio_path"],
                    "duration_sec": result["duration_sec"],
                    "voice_id": result["voice_id"],
                    "tts_engine": result["tts_engine"],
                    "sample_rate": result["sample_rate"],
                    "stage": "synthesized",
                })
            else:
                self.db.update_sample(sid, {
                    "stage": "failed",
                    "error_message": result.get("error", "TTS failed"),
                })

            if (i + 1) % self.batch_size == 0:
                logger.info(f"   Synthesized {i + 1}/{len(texts)} samples")
                if self.checkpoint_enabled:
                    self.db.save_checkpoint("synthesis", self.run_id, sid, i + 1)

    def _synthesize_with_retry(self, sample_id: str, text: str) -> Dict:
        """Synthesize with retry logic."""
        for attempt in range(self.max_retries):
            result = self.tts.synthesize(sample_id, text)
            if result["success"]:
                return result

            if attempt < self.max_retries - 1:
                backoff = self.retry_backoff[min(attempt, len(self.retry_backoff) - 1)]
                logger.warning(f"   Retry {attempt + 1} for {sample_id} after {backoff}s")
                time.sleep(backoff)

            self.db.update_sample(sample_id, {"retry_count": attempt + 1})

        return {"success": False, "error": f"Failed after {self.max_retries} retries"}

    def _stage_augment(self):
        """Stage 3: Apply augmentations to synthesized audio."""
        samples = self.db.get_samples_by_stage("synthesized", limit=9999)
        for i, sample in enumerate(samples):
            result = self.augmenter.augment(
                sample["id"],
                sample["audio_path_raw"],
                sample.get("sample_rate", 16000),
            )
            self.db.update_sample(sample["id"], {
                "audio_path_augmented": result["audio_path"],
                "augmentations_json": result["augmentations"],
                "stage": "augmented",
            })

            if (i + 1) % self.batch_size == 0:
                logger.info(f"   Augmented {i + 1}/{len(samples)} samples")

    def _stage_score_quality(self):
        """Stage 4: Score quality for all augmented samples."""
        samples = self.db.get_samples_by_stage("augmented", limit=9999)
        for i, sample in enumerate(samples):
            audio_path = sample.get("audio_path_augmented") or sample.get("audio_path_raw")
            text = sample.get("text", "")

            result = self.scorer.score_sample(audio_path, text)

            self.db.update_sample(sample["id"], {
                "quality_score": result["quality_score"],
                "quality_breakdown_json": result["quality_breakdown"],
                "review_status": result["review_status"],
                "duration_sec": result["duration_sec"],
                "stage": "quality_scored",
            })

            if (i + 1) % self.batch_size == 0:
                logger.info(f"   Scored {i + 1}/{len(samples)} samples")

    def _inject_bad_samples(self, count: int = 5):
        """
        Intentionally create bad samples to demonstrate quality filtering.
        This shows the pipeline's ability to detect and reject poor data.
        """
        bad_cases = [
            {"type": "too_short", "text": "آه", "duration": 0.3},
            {"type": "too_long_silence", "text": "مرحبا", "silence_ratio": 0.8},
            {"type": "non_arabic", "text": "Hello how are you today my friend"},
            {"type": "repetitive", "text": "أنا رايح أنا رايح أنا رايح أنا رايح أنا رايح"},
            {"type": "noisy", "text": "السلام عليكم ورحمة الله", "noise_level": 0.9},
        ]

        for i, case in enumerate(bad_cases[:count]):
            sid = f"ssdp_bad_{i:03d}"
            text = case["text"]

            # Generate intentionally bad audio
            audio_path = os.path.join(
                self.config.get("storage", {}).get("audio_aug_dir", "data/audio/augmented"),
                f"{sid}.wav"
            )

            from src.utils.audio import write_wav
            sr = 16000

            if case["type"] == "too_short":
                samples = [random.uniform(-0.1, 0.1) for _ in range(int(0.3 * sr))]
            elif case["type"] == "too_long_silence":
                speech = [random.uniform(-0.3, 0.3) for _ in range(int(0.5 * sr))]
                silence = [0.0] * int(4.0 * sr)
                samples = speech + silence
            elif case["type"] == "noisy":
                samples = [random.gauss(0, 0.5) for _ in range(int(3.0 * sr))]
            else:
                # Generic short audio for text issues
                samples = [0.3 * random.uniform(-1, 1) for _ in range(int(2.0 * sr))]

            write_wav(audio_path, samples, sr)

            # Score it
            result = self.scorer.score_sample(audio_path, text)

            self.db.insert_sample({
                "id": sid,
                "text": text,
                "text_normalized": text,
                "scenario": f"bad_sample_{case['type']}",
                "audio_path_raw": audio_path,
                "audio_path_augmented": audio_path,
                "duration_sec": result["duration_sec"],
                "quality_score": result["quality_score"],
                "quality_breakdown_json": result["quality_breakdown"],
                "review_status": result["review_status"],
                "tts_engine": "simulation_bad",
                "voice_id": "bad_test",
                "stage": "quality_scored",
                "tags_json": [f"intentional_bad:{case['type']}"],
            })

            logger.info(f"   Bad sample '{case['type']}': score={result['quality_score']:.3f} → {result['review_status']}")

    def _print_summary(self, stats: Dict):
        """Print pipeline run summary."""
        logger.info(f"\n{'='*60}")
        logger.info("📋 PIPELINE RUN SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"Run ID: {self.run_id}")
        logger.info(f"Elapsed: {stats.get('elapsed_seconds', 0)}s")

        if "stage" in stats:
            logger.info(f"\nStage distribution:")
            for stage, count in stats["stage"].items():
                logger.info(f"  {stage}: {count}")

        if "review_status" in stats:
            logger.info(f"\nReview status:")
            for status, count in stats["review_status"].items():
                icon = "✅" if status == "accepted" else "❌" if status == "rejected" else "⏳"
                logger.info(f"  {icon} {status}: {count}")

        if "quality" in stats:
            q = stats["quality"]
            logger.info(f"\nQuality scores:")
            logger.info(f"  Average: {q.get('avg_q', 0):.3f}")
            logger.info(f"  Min: {q.get('min_q', 0):.3f}")
            logger.info(f"  Max: {q.get('max_q', 0):.3f}")

        export = stats.get("export", {})
        if export:
            logger.info(f"\nExport: {export.get('total_samples', 0)} samples")
        logger.info(f"{'='*60}")
