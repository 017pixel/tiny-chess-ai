#!/usr/bin/env python3
"""Neural-only puzzle evaluation with fixed-depth Stockfish oracle and paired CIs.

Examples
--------
Dev diagnostic (safe for tuning):
    python3 scripts/research_eval_puzzles.py \
      --dataset data/research/followup-20270101/artifacts/dev_pool.jsonl.gz \
      --purpose dev --limit 200 \
      --checkpoint baseline=data/runs/chess-strategic/checkpoints/chess-strategic-it13120-g419840.pt \
      --checkpoint candidate=data/candidates/potential-s101/runs/chess-potential-s101/checkpoints/chess-potential-s101-it2050-g524800.pt \
      --output /tmp/opencode/dev_eval.json

Final holdout (only for a frozen, selected candidate, never for tuning):
    python3 scripts/research_eval_puzzles.py \
      --dataset data/research/followup-20270101/artifacts/final_holdout.json \
      --purpose final --oracle-depth 12 ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinychess.chess8.puzzle_eval import (  # noqa: E402
    StockfishOracle, evaluate_checkpoint_on_puzzles, load_puzzle_positions,
    paired_comparison,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _parse_checkpoint(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("checkpoint must be LABEL=PATH")
    label, path = text.split("=", 1)
    return label.strip(), Path(path).expanduser().resolve()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--purpose", choices=["dev", "final"], default="dev")
    parser.add_argument("--checkpoint", action="append", type=_parse_checkpoint, required=True)
    parser.add_argument("--baseline", default=None, help="label for paired comparisons (default: first)")
    parser.add_argument("--oracle", default="/usr/games/stockfish")
    parser.add_argument("--oracle-depth", type=int, default=12)
    parser.add_argument("--oracle-nodes", type=int, default=None)
    parser.add_argument("--no-oracle", action="store_true")
    parser.add_argument("--alt-cp", type=int, default=50)
    parser.add_argument("--blunder-cp", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--resamples", type=int, default=4000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--progress", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-puzzle-output", type=Path, default=None)
    args = parser.parse_args(argv)

    dataset = args.dataset.expanduser().resolve()
    positions, meta = load_puzzle_positions(dataset)
    if args.limit:
        positions = positions[: args.limit]
    if not positions:
        raise SystemExit("dataset has no positions")
    if bool(meta.get("frozen")) and args.purpose != "final":
        raise SystemExit(
            "refusing to use the frozen final holdout for dev/tuning; pass --purpose final only "
            "for the single final candidate report"
        )
    if args.purpose == "final" and not bool(meta.get("frozen")):
        raise SystemExit("--purpose final requires a frozen holdout dataset with frozen=true")

    labels = [label for label, _ in args.checkpoint]
    if len(set(labels)) != len(labels):
        raise SystemExit("duplicate checkpoint labels")
    baseline_label = args.baseline or labels[0]
    if baseline_label not in labels:
        raise SystemExit("baseline label not found in --checkpoint list")

    oracle = None
    if not args.no_oracle:
        oracle = StockfishOracle(
            args.oracle, depth=args.oracle_depth, nodes=args.oracle_nodes,
        )
    try:
        results = {}
        for label, path in args.checkpoint:
            if not path.exists():
                raise SystemExit(f"checkpoint not found: {path}")
            print(f"evaluating {label}: {path}", flush=True)
            res = evaluate_checkpoint_on_puzzles(
                path, positions, oracle, device=args.device,
                alt_cp=args.alt_cp, miss_threshold_cp=args.blunder_cp,
                limit=None, progress=args.progress,
            )
            res["label"] = label
            res["checkpoint_sha256"] = _sha256_file(path)
            results[label] = res
    finally:
        if oracle is not None:
            oracle.close()

    comparisons = {}
    for label in labels:
        if label == baseline_label:
            continue
        comparisons[f"{label}_minus_{baseline_label}"] = paired_comparison(
            results[label], results[baseline_label],
            seed=args.seed, resamples=args.resamples,
        )

    output_payload = {
        "schema": "tinychess-puzzle-eval-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": args.purpose,
        "dataset": str(dataset),
        "dataset_sha256": _sha256_file(dataset),
        "dataset_meta": {k: v for k, v in meta.items() if k not in ("positions",)},
        "count": len(positions),
        "seed": args.seed,
        "resamples": args.resamples,
        "oracle": None if oracle is None else {
            "path": str(Path(args.oracle).resolve()),
            "depth": args.oracle_depth,
            "nodes": args.oracle_nodes,
            "deterministic": "Threads=1, MultiPV=1, fixed depth/nodes",
        },
        "thresholds": {
            "alternative_equal_cp": args.alt_cp,
            "blunder_cp": args.blunder_cp,
        },
        "definitions": {
            "top1": "deterministic masked logit argmax at the solver position after Moves[0]",
            "top3": "expected solution move or a Stockfish-equivalent move within alt_cp / preserved forced mate in top 3",
            "solution": "top1 accepted at every solver turn of the published line; equivalent moves allowed via oracle",
            "blunder": "non-mate position and >blunder_cp CP loss (mate misses counted separately)",
            "cp_loss": "max(0, best_cp - candidate_cp) from fixed-depth Stockfish; mate cases separated",
        },
        "baseline_label": baseline_label,
        "checkpoints": {
            label: {
                "path": results[label]["checkpoint"],
                "sha256": results[label]["checkpoint_sha256"],
                "elapsed_seconds": results[label]["elapsed_seconds"],
            } for label in labels
        },
        "results": {
            label: {k: v for k, v in results[label].items() if k != "per_puzzle"}
            for label in labels
        },
        "paired_comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2) + "\n")
    if args.per_puzzle_output is not None:
        args.per_puzzle_output.parent.mkdir(parents=True, exist_ok=True)
        args.per_puzzle_output.write_text(json.dumps({
            label: results[label].get("per_puzzle", []) for label in labels
        }, ensure_ascii=False) + "\n")
    print(json.dumps({
        label: {
            "count": results[label]["count"],
            "top1_rate": results[label]["top1_rate"],
            "top3_rate": results[label]["top3_rate"],
            "solution_accepted_rate": results[label]["solution_accepted_rate"],
            "blunder_rate": results[label]["blunder_rate"],
            "mate_miss_rate": results[label]["mate_miss_rate"],
            "cp_loss_median": results[label]["cp_loss_median"],
            "illegal_moves": results[label]["illegal_moves"],
        } for label in labels
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
