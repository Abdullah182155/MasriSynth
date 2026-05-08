"""Dataset exporter — produces clean, training-ready datasets."""

import os
import json
import shutil
import logging
from typing import Dict, List
from datetime import datetime

from src.utils.db import SSDPDatabase

logger = logging.getLogger("ssdp.export")


class DatasetExporter:
    """Exports accepted samples into a structured, training-ready dataset."""

    def __init__(self, config: Dict):
        exp_cfg = config.get("export", {})
        self.include_rejected = exp_cfg.get("include_rejected", False)
        self.audio_subdir = exp_cfg.get("audio_subdir", "audio")
        self.manifest_name = exp_cfg.get("manifest_name", "manifest.jsonl")
        self.exports_dir = config.get("storage", {}).get("exports_dir", "data/exports")

    def export(self, db: SSDPDatabase, run_id: str = None) -> Dict:
        """
        Export dataset from database.
        Returns export stats.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export_name = f"ssdp_dataset_{timestamp}"
        if run_id:
            export_name = f"ssdp_{run_id}_{timestamp}"

        export_dir = os.path.join(self.exports_dir, export_name)
        audio_dir = os.path.join(export_dir, self.audio_subdir)
        os.makedirs(audio_dir, exist_ok=True)

        # Get samples
        if self.include_rejected:
            samples = db.get_all_samples()
        else:
            samples = db.get_accepted_samples()

        manifest_path = os.path.join(export_dir, self.manifest_name)
        exported = 0
        rejected_count = 0

        with open(manifest_path, "w", encoding="utf-8") as mf:
            for sample in samples:
                record = self._build_record(sample, audio_dir, export_dir)
                if record is None:
                    rejected_count += 1
                    continue

                mf.write(json.dumps(record, ensure_ascii=False) + "\n")
                exported += 1

        # Write summary
        summary = {
            "dataset_name": export_name,
            "exported_at": datetime.utcnow().isoformat() + "Z",
            "total_samples": exported,
            "rejected_samples": rejected_count,
            "format": "jsonl",
            "audio_format": "wav",
            "sample_rate": 16000,
        }

        summary_path = os.path.join(export_dir, "dataset_info.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported {exported} samples to {export_dir}")
        return summary

    def _build_record(self, sample: Dict, audio_dir: str, export_dir: str) -> Dict:
        """Build a single manifest record and copy audio."""
        # Find audio file
        audio_src = sample.get("audio_path_augmented") or sample.get("audio_path_raw")
        if not audio_src or not os.path.exists(audio_src):
            return None

        # Copy audio to export dir
        audio_filename = f"{sample['id']}.wav"
        audio_dst = os.path.join(audio_dir, audio_filename)
        shutil.copy2(audio_src, audio_dst)

        # Parse JSON fields
        quality_breakdown = sample.get("quality_breakdown_json", "{}")
        if isinstance(quality_breakdown, str):
            try:
                quality_breakdown = json.loads(quality_breakdown)
            except json.JSONDecodeError:
                quality_breakdown = {}

        tags = sample.get("tags_json", "[]")
        if isinstance(tags, str):
            try:
                tags = json.loads(tags)
            except json.JSONDecodeError:
                tags = []

        augmentations = sample.get("augmentations_json", "[]")
        if isinstance(augmentations, str):
            try:
                augmentations = json.loads(augmentations)
            except json.JSONDecodeError:
                augmentations = []

        persona = sample.get("persona_json", "{}")
        if isinstance(persona, str):
            try:
                persona = json.loads(persona)
            except json.JSONDecodeError:
                persona = {}

        # Build record
        return {
            "id": sample["id"],
            "audio_path": f"{self.audio_subdir}/{audio_filename}",
            "text": sample.get("text", ""),
            "text_normalized": sample.get("text_normalized", sample.get("text", "")),
            "duration_sec": sample.get("duration_sec", 0),
            "sample_rate": sample.get("sample_rate", 16000),
            "quality_score": sample.get("quality_score", 0),
            "quality_breakdown": quality_breakdown,
            "review_status": sample.get("review_status", "unknown"),
            "tags": tags,
            "tts_engine": sample.get("tts_engine", "unknown"),
            "voice_id": sample.get("voice_id", "unknown"),
            "scenario": sample.get("scenario", "unknown"),
            "augmentations": augmentations,
            "prompt_persona": persona,
            "created_at": sample.get("created_at", ""),
        }
