"""Reconcile saved false-support cases to exact FEVER evidence-set inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    import sys

    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    from scripts.phase6.phase6_4_11_alignment import run_alignment_audit
else:
    from .phase6_4_11_alignment import run_alignment_audit


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "results" / "phase6" / "4_11_alignment_audit_v2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="New output directory; existing non-identical output is never overwritten.",
    )
    args = parser.parse_args()
    summary = run_alignment_audit(args.output_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
