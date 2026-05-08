"""SQLite database operations for SSDP metadata storage."""

import sqlite3
import os
import json
from typing import Optional, Dict, List, Any
from datetime import datetime


class SSDPDatabase:
    """Manages all metadata persistence for the pipeline."""

    def __init__(self, db_path: str = "data/metadata/ssdp.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self):
        """Create all required tables if they don't exist."""
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS samples (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                text_normalized TEXT,
                scenario TEXT,
                persona_json TEXT,
                voice_id TEXT,
                tts_engine TEXT,
                audio_path_raw TEXT,
                audio_path_augmented TEXT,
                duration_sec REAL,
                sample_rate INTEGER DEFAULT 16000,
                augmentations_json TEXT DEFAULT '[]',
                quality_score REAL,
                quality_breakdown_json TEXT,
                review_status TEXT DEFAULT 'pending',
                reviewer_id TEXT,
                tags_json TEXT DEFAULT '[]',
                stage TEXT DEFAULT 'text_generated',
                retry_count INTEGER DEFAULT 0,
                error_message TEXT,
                created_at TEXT,
                updated_at TEXT
            );

            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id TEXT PRIMARY KEY,
                started_at TEXT,
                completed_at TEXT,
                status TEXT DEFAULT 'running',
                config_json TEXT,
                stats_json TEXT
            );

            CREATE TABLE IF NOT EXISTS checkpoints (
                stage TEXT NOT NULL,
                run_id TEXT NOT NULL,
                last_sample_id TEXT,
                batch_index INTEGER,
                completed_at TEXT,
                PRIMARY KEY (stage, run_id)
            );

            CREATE INDEX IF NOT EXISTS idx_samples_stage ON samples(stage);
            CREATE INDEX IF NOT EXISTS idx_samples_review ON samples(review_status);
            CREATE INDEX IF NOT EXISTS idx_samples_score ON samples(quality_score);
        """)
        self.conn.commit()

    # --- Sample CRUD ---

    def insert_sample(self, sample: Dict[str, Any]) -> None:
        """Insert a new sample record."""
        now = datetime.utcnow().isoformat() + "Z"
        sample.setdefault("created_at", now)
        sample.setdefault("updated_at", now)

        # Serialize JSON fields
        for key in ["persona_json", "augmentations_json", "quality_breakdown_json", "tags_json"]:
            if key in sample and isinstance(sample[key], (dict, list)):
                sample[key] = json.dumps(sample[key], ensure_ascii=False)

        cols = ", ".join(sample.keys())
        placeholders = ", ".join(["?"] * len(sample))
        self.conn.execute(
            f"INSERT OR REPLACE INTO samples ({cols}) VALUES ({placeholders})",
            list(sample.values()),
        )
        self.conn.commit()

    def update_sample(self, sample_id: str, updates: Dict[str, Any]) -> None:
        """Update fields on an existing sample."""
        updates["updated_at"] = datetime.utcnow().isoformat() + "Z"
        for key in ["augmentations_json", "quality_breakdown_json", "tags_json"]:
            if key in updates and isinstance(updates[key], (dict, list)):
                updates[key] = json.dumps(updates[key], ensure_ascii=False)

        set_clause = ", ".join([f"{k} = ?" for k in updates.keys()])
        self.conn.execute(
            f"UPDATE samples SET {set_clause} WHERE id = ?",
            list(updates.values()) + [sample_id],
        )
        self.conn.commit()

    def get_sample(self, sample_id: str) -> Optional[Dict]:
        """Get a single sample by ID."""
        row = self.conn.execute(
            "SELECT * FROM samples WHERE id = ?", (sample_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_samples_by_stage(self, stage: str, limit: int = 100) -> List[Dict]:
        """Get samples at a specific pipeline stage."""
        rows = self.conn.execute(
            "SELECT * FROM samples WHERE stage = ? ORDER BY created_at LIMIT ?",
            (stage, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_samples_for_review(self, limit: int = 50) -> List[Dict]:
        """Get samples pending human review (borderline quality)."""
        rows = self.conn.execute(
            """SELECT * FROM samples
               WHERE review_status = 'pending' AND stage = 'quality_scored'
               ORDER BY quality_score ASC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_accepted_samples(self) -> List[Dict]:
        """Get all accepted samples for export."""
        rows = self.conn.execute(
            """SELECT * FROM samples
               WHERE review_status = 'accepted'
               ORDER BY created_at"""
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_samples(self) -> List[Dict]:
        """Get all samples."""
        rows = self.conn.execute("SELECT * FROM samples ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]

    def get_failed_samples(self, max_retries: int = 3) -> List[Dict]:
        """Get samples that failed but can be retried."""
        rows = self.conn.execute(
            """SELECT * FROM samples
               WHERE stage = 'failed' AND retry_count < ?
               ORDER BY retry_count ASC""",
            (max_retries,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> Dict:
        """Get pipeline statistics."""
        stats = {}
        for col in ["stage", "review_status", "tts_engine", "voice_id", "scenario"]:
            rows = self.conn.execute(
                f"SELECT {col}, COUNT(*) as cnt FROM samples GROUP BY {col}"
            ).fetchall()
            stats[col] = {r[col]: r["cnt"] for r in rows if r[col]}

        row = self.conn.execute(
            "SELECT AVG(quality_score) as avg_q, MIN(quality_score) as min_q, "
            "MAX(quality_score) as max_q, COUNT(*) as total FROM samples"
        ).fetchone()
        stats["quality"] = dict(row) if row else {}
        return stats

    # --- Checkpoint ---

    def save_checkpoint(self, stage: str, run_id: str, last_sample_id: str, batch_index: int):
        """Save a checkpoint for pipeline resumption."""
        self.conn.execute(
            """INSERT OR REPLACE INTO checkpoints (stage, run_id, last_sample_id, batch_index, completed_at)
               VALUES (?, ?, ?, ?, ?)""",
            (stage, run_id, last_sample_id, batch_index, datetime.utcnow().isoformat() + "Z"),
        )
        self.conn.commit()

    def get_checkpoint(self, stage: str, run_id: str) -> Optional[Dict]:
        """Get last checkpoint for a stage."""
        row = self.conn.execute(
            "SELECT * FROM checkpoints WHERE stage = ? AND run_id = ?",
            (stage, run_id),
        ).fetchone()
        return dict(row) if row else None

    # --- Pipeline Runs ---

    def start_run(self, run_id: str, config: Dict):
        """Record a new pipeline run."""
        self.conn.execute(
            "INSERT INTO pipeline_runs (run_id, started_at, config_json) VALUES (?, ?, ?)",
            (run_id, datetime.utcnow().isoformat() + "Z", json.dumps(config, ensure_ascii=False)),
        )
        self.conn.commit()

    def complete_run(self, run_id: str, stats: Dict):
        """Mark a pipeline run as complete."""
        self.conn.execute(
            "UPDATE pipeline_runs SET completed_at = ?, status = 'completed', stats_json = ? WHERE run_id = ?",
            (datetime.utcnow().isoformat() + "Z", json.dumps(stats, ensure_ascii=False), run_id),
        )
        self.conn.commit()

    def close(self):
        """Close the database connection."""
        self.conn.close()
