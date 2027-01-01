#!/usr/bin/env python3
"""Paired neural-only battles: anchors + direct checkpoint duels.

All networks use deterministic masked argmax (no search, no engine moves).
Opening pairs use the fixed 32-pair suite in ``tinychess.chess8.evaluate`` and
swap colours; every checkpoint sees identical seeds, openings, rules and ply
cap.  Summary fields separate W/D/L, Win%=W/N, Score=(W+0.5D)/N, ply-cap draws,
real draws and 95% confidence intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinychess.chess8.evaluate import (  # noqa: E402
    ANCHOR_ORDER, evaluate_vs_opponent, run_duel,
)
from tinychess.chess8.network import load_checkpoint  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _parse_labeled(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    label, path = text.split("=", 1)
    return label.strip(), Path(path).expanduser().resolve()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", type=_parse_labeled, required=True)
    parser.add_argument("--duel", action="append", type=_parse_labeled, default=[],
                        help="frozen opponent checkpoint(s) for direct matches")
    parser.add_argument("--games-random", type=int, default=300)
    parser.add_argument("--games-greedy", type=int, default=300)
    parser.add_argument("--games-minimax2", type=int, default=200)
    parser.add_argument("--games-minimax3", type=int, default=100)
    parser.add_argument("--duel-games", type=int, default=200)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    counts = {
        "random": args.games_random,
        "greedy": args.games_greedy,
        "minimax_d2": args.games_minimax2,
        "minimax_d3": args.games_minimax3,
    }
    # Fixed seed per anchor, identical for every checkpoint, matching the
    # production evaluation convention (base seed + anchor index * 1000).
    anchor_seeds = {
        anchor: int(args.seed) + idx * 1000
        for idx, anchor in enumerate(ANCHOR_ORDER)
    }
    checkpoints = {}
    for label, path in args.checkpoint:
        if not path.exists():
            raise SystemExit(f"checkpoint not found: {path}")
        checkpoints[label] = path
    duel_targets = {}
    for label, path in args.duel:
        if not path.exists():
            raise SystemExit(f"duel checkpoint not found: {path}")
        duel_targets[label] = path

    started = time.time()
    out = {
        "schema": "tinychess-research-battles-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "neural_only": True,
            "deterministic_policy": "masked argmax, no search/engine moves, no epsilon",
            "opening_pairs": 32,
            "opening_source": "tinychess.chess8.evaluate.EVALUATION_OPENINGS",
            "colours_swapped": True,
            "max_plies": args.max_plies,
            "anchor_games": counts,
            "duel_games": args.duel_games,
            "seed": args.seed,
            "anchor_seeds": anchor_seeds,
            "duel_seed": args.seed,
            "definitions": {
                "win_rate": "W/N",
                "score": "(W + 0.5*D)/N",
                "ply_cap_draws": "draws ending at the artificial ply cap (separate)",
                "real_draws": "draws from stalemate/insufficient/repetition/fifty/75 move (separate)",
                "ci": "conservative envelope of paired cluster bootstrap and Wilson 95% intervals",
                "elo": "relative anchor/duel Elo only, not human/FIDE Elo",
            },
        },
        "checkpoints": {
            label: {"path": str(path), "sha256": _sha256_file(path)}
            for label, path in checkpoints.items()
        },
        "duel_targets": {
            label: {"path": str(path), "sha256": _sha256_file(path)}
            for label, path in duel_targets.items()
        },
        "results": {},
        "duels": {},
    }
    try:
        for label, path in checkpoints.items():
            model, extra = load_checkpoint(path, device)
            result = {"checkpoint_extra": extra, "anchors": {}}
            for anchor in ANCHOR_ORDER:
                games = int(counts[anchor])
                if games <= 0:
                    continue
                summary = evaluate_vs_opponent(
                    model, anchor, games, anchor_seeds[anchor], device,
                    max_plies=args.max_plies,
                )
                summary["opponent"] = anchor
                result["anchors"][anchor] = summary
                print(
                    f"{label} vs {anchor}: {summary['wins']}/{summary['draws']}/{summary['losses']} "
                    f"win%={summary['win_rate']:.3f} score={summary['score']:.3f} "
                    f"CI=[{summary['ci_low']:.3f},{summary['ci_high']:.3f}]",
                    flush=True,
                )
            out["results"][label] = result
            for duel_label, duel_path in duel_targets.items():
                opponent, _ = load_checkpoint(duel_path, device)
                summary = run_duel(
                    model, label, opponent, duel_label, args.duel_games, device,
                    seed=args.seed, max_plies=args.max_plies, stochastic=False,
                )
                out["duels"][f"{label}_vs_{duel_label}"] = summary
                print(
                    f"{label} vs {duel_label}: {summary['wins']}/{summary['draws']}/{summary['losses']} "
                    f"win%={summary['win_rate']:.3f} score={summary['score']:.3f} "
                    f"CI=[{summary['ci_low']:.3f},{summary['ci_high']:.3f}]",
                    flush=True,
                )
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out["elapsed_seconds"] = round(time.time() - started, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
