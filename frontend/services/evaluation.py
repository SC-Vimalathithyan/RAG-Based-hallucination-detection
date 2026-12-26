"""Read-only loading and validation of saved Phase 6.4.13 summaries."""

import json
from pathlib import Path
from typing import Any

from src.rag.run_rag import PROJECT_ROOT


EVALUATION_DIRECTORY = Path("results/phase6/4_13_end_to_end_v1")
COMPARISON_PATH = Path("results/phase6/4_13_comparison_v1/comparison_summary.json")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_frozen_evaluation_summaries(
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Load saved paper_dev summaries without recalculating any metrics."""
    root = Path(project_root)
    summaries = {
        method: _read_json(
            root / EVALUATION_DIRECTORY / f"{method}_k5" / "evaluation_summary.json"
        )
        for method in ("tfidf", "embedding")
    }
    comparison = _read_json(root / COMPARISON_PATH)

    for method, summary in summaries.items():
        if summary.get("split") != "paper_dev":
            raise ValueError(f"{method} summary is not a paper_dev evaluation.")
        if summary.get("configuration", {}).get("paper_test_used") is not False:
            raise ValueError(
                f"{method} summary does not explicitly record paper_test as unused."
            )
    if comparison.get("split") != "paper_dev":
        raise ValueError("The paired comparison is not a paper_dev evaluation.")

    return {
        "runs": summaries,
        "comparison": comparison,
    }
