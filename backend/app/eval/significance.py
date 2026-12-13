"""Are the nDCG@10 gaps between saved configs real, or noise from the choice of queries?

`uv run python -m app.eval.significance` (reads eval/results; runs no searches)
"""

import argparse
import json
import random
from statistics import fmean

from app.config import get_settings


def paired_p_value(a: list[float], b: list[float], rounds: int = 10_000) -> float:
    """Two-sided paired randomization test: how often does randomly swapping the two systems'
    scores per query give a mean gap at least as large as the real one?"""
    diffs = [x - y for x, y in zip(a, b, strict=True) if x != y]
    observed = abs(sum(diffs)) - 1e-9
    rng = random.Random(0)
    hits = sum(abs(sum(d * rng.choice((-1, 1)) for d in diffs)) >= observed for _ in range(rounds))
    return (hits + 1) / (rounds + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare saved configs against a baseline.")
    parser.add_argument("--baseline", default="hybrid")
    args = parser.parse_args()
    s = get_settings()
    scores = {}
    for path in (s.results_dir / s.dataset).glob("*.json"):
        result = json.loads(path.read_text())
        scores[result["config"]] = {q: r["ndcg@10"] for q, r in result["per_query"].items()}
    base = scores.pop(args.baseline)
    print(f"nDCG@10 vs {args.baseline} ({len(base)} queries)")
    for name, per_query in sorted(scores.items(), key=lambda kv: -fmean(kv[1].values())):
        a, b = [per_query[q] for q in base], list(base.values())
        print(f"{name:<18}{fmean(a) - fmean(b):>+8.3f}   p = {paired_p_value(a, b):.3f}")


if __name__ == "__main__":
    main()
