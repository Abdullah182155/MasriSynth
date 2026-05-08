"""CLI entry point — run the full SSDP pipeline."""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import get_logger
from src.pipeline.orchestrator import PipelineOrchestrator


def main():
    parser = argparse.ArgumentParser(
        description="SSDP — Synthetic Speech Data Pipeline for Egyptian Arabic STT"
    )
    parser.add_argument(
        "-n", "--num-samples", type=int, default=50,
        help="Number of samples to generate (default: 50)"
    )
    parser.add_argument(
        "-c", "--config", type=str, default="config/settings.yaml",
        help="Path to config file"
    )
    args = parser.parse_args()

    logger = get_logger("main", level="INFO")
    logger.info("🚀 Starting SSDP Pipeline...")

    try:
        pipeline = PipelineOrchestrator(config_path=args.config)
        stats = pipeline.run(num_samples=args.num_samples)
        logger.info("✅ Pipeline completed successfully!")
        return 0
    except KeyboardInterrupt:
        logger.warning("⚠️ Pipeline interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"❌ Pipeline failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
