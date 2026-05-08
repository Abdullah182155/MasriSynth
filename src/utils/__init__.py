"""Structured logging for SSDP pipeline."""

import logging
import json
import os
import sys
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """Formats log records as JSON lines for structured logging."""

    def format(self, record):
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "module": record.module,
            "function": record.funcName,
            "message": record.getMessage(),
        }
        if hasattr(record, "stage"):
            log_entry["stage"] = record.stage
        if hasattr(record, "sample_id"):
            log_entry["sample_id"] = record.sample_id
        if hasattr(record, "metrics"):
            log_entry["metrics"] = record.metrics
        if record.exc_info and record.exc_info[1]:
            log_entry["error"] = str(record.exc_info[1])
            log_entry["error_type"] = type(record.exc_info[1]).__name__
        return json.dumps(log_entry, ensure_ascii=False)


def get_logger(name: str, log_dir: str = "data/logs", level: str = "INFO") -> logging.Logger:
    """
    Create a logger that writes structured JSON to file and readable text to console.

    Args:
        name: Logger name (usually module name).
        log_dir: Directory for log files.
        level: Logging level string.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(f"ssdp.{name}")

    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    # --- Console handler (human-readable) ---
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "%(asctime)s │ %(levelname)-7s │ %(name)-20s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    console.setFormatter(console_fmt)
    logger.addHandler(console)

    # --- File handler (structured JSON) ---
    os.makedirs(log_dir, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"ssdp_{date_str}.jsonl"),
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JSONFormatter())
    logger.addHandler(file_handler)

    return logger


def log_stage(logger: logging.Logger, stage: str, message: str, **kwargs):
    """Log a message with pipeline stage context."""
    extra = {"stage": stage}
    extra.update(kwargs)
    logger.info(message, extra=extra)
