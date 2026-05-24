from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.evaluator import ReIDEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved WILDTRACK Re-ID outputs.")
    parser.add_argument("--outputs", default="outputs", help="Path to outputs directory.")
    parser.add_argument("--calibrate", action="store_true", help="Evaluate a range of similarity thresholds.")
    parser.add_argument("--thresholds", default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85")
    args = parser.parse_args()

    evaluator = ReIDEvaluator(Path(args.outputs))
    if args.calibrate:
        thresholds = [float(item.strip()) for item in args.thresholds.split(",") if item.strip()]
        result = evaluator.calibrate(thresholds)
    else:
        result = evaluator.evaluate()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
