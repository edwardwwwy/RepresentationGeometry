"""Repository locations used by the analysis and replay scripts."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QWEN_RESULTS = PROJECT_ROOT / "experiment_results" / "qwen"
QWEN_RUNS = PROJECT_ROOT / "local_runs" / "qwen"
VISION_ARCHIVE = PROJECT_ROOT / "research_history" / "vision_models"
FIGURES = PROJECT_ROOT / "assets" / "figures"
