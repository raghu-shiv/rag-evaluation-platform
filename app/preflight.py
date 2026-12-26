"""Print the evaluation plan without importing DeepEval or contacting services."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from app.config import settings
from app.evaluation_plan import evaluation_execution_plan, load_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(settings.eval_dataset_path),
        help="JSONL dataset path (default: EVAL_DATASET_PATH)",
    )
    args = parser.parse_args(argv)
    try:
        cases = load_dataset(args.dataset)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    result = {
        "mode": "provider_free_preflight",
        "dataset": {
            "path": str(args.dataset),
            "sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        },
        "execution_plan": evaluation_execution_plan(cases),
        "external_requests_made": False,
        "reports_or_baselines_written": False,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
