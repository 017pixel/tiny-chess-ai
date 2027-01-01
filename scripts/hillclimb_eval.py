#!/usr/bin/env python3
"""Reproducible checkpoint evaluation for the 8x8 hill-climb.

Uses fixed paired openings, colour swap, fixed seeds and reports Wilson plus
paired-bootstrap intervals.  Optionally evaluates the dev tactical suite or
the independent Lichess CC0 holdout (never used for training/selection).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tinychess.chess8.benchmark import evaluate_tactics  # noqa: E402
from tinychess.chess8.evaluate import (  # noqa: E402
    ANCHOR_ORDER, ANCHOR_WEIGHTS, EVALUATION_OPENINGS, composite_lower_bound,
    composite_score, evaluate_vs_opponent, run_duel,
)
from tinychess.chess8.network import load_checkpoint  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--games-random", type=int, default=200)
    ap.add_argument("--games-greedy", type=int, default=200)
    ap.add_argument("--games-minimax2", type=int, default=100)
    ap.add_argument("--games-minimax3", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--openings", type=int, default=32)
    ap.add_argument("--tactics", choices=["none", "dev", "holdout", "both"], default="none")
    ap.add_argument("--tactical-depth", type=int, default=8)
    ap.add_argument("--duel-checkpoint", default=None, help="optional direct paired duel opponent checkpoint")
    ap.add_argument("--duel-games", type=int, default=200)
    ap.add_argument("--output", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    model, extra = load_checkpoint(args.checkpoint, device)
    counts = {
        "random": args.games_random,
        "greedy": args.games_greedy,
        "minimax_d2": args.games_minimax2,
        "minimax_d3": args.games_minimax3,
    }
    openings = EVALUATION_OPENINGS[: max(2, args.openings)]
    started = time.time()
    rows = []
    eval_rows = []
    for idx, opponent in enumerate(ANCHOR_ORDER):
        n = int(counts.get(opponent, 0))
        if n <= 0:
            continue
        t0 = time.time()
        s = evaluate_vs_opponent(
            model, opponent, n, args.seed + idx * 1000, device,
            max_plies=args.max_plies, openings=openings,
        )
        s["opponent"] = opponent
        s["seconds"] = round(time.time() - t0, 2)
        rows.append(s)
        eval_rows.append({"opponent": opponent, "score": s["score"], "ci_low": s["ci_low"]})

    out = {
        "label": args.label or Path(args.checkpoint).stem,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_extra": extra,
        "device": str(device),
        "seed": args.seed,
        "openings": len(openings),
        "max_plies": args.max_plies,
        "settings": counts,
        "anchors": rows,
        "composite": composite_score(eval_rows) if len(eval_rows) == len(ANCHOR_ORDER) else None,
        "composite_lb": composite_lower_bound(eval_rows) if len(eval_rows) == len(ANCHOR_ORDER) else None,
        "anchor_weights": ANCHOR_WEIGHTS,
        "duration_s": round(time.time() - started, 2),
    }
    if args.duel_checkpoint:
        other, _ = load_checkpoint(args.duel_checkpoint, device)
        duel = run_duel(
            model, args.label or Path(args.checkpoint).stem, other,
            Path(args.duel_checkpoint).stem, int(args.duel_games), device,
            seed=args.seed, max_plies=args.max_plies, openings=openings,
        )
        out["duel"] = duel
    if args.tactics in ("dev", "holdout", "both"):
        from tinychess.chess8.benchmark import TACTICAL_SUITE
        from tinychess.chess8.tactics_holdout import HOLDOUT_SOURCE, TACTICAL_HOLDOUT
        out["tactical_dev"] = evaluate_tactics(model, device, depth=args.tactical_depth, suite=TACTICAL_SUITE) if args.tactics in ("dev", "both") else None
        if args.tactics in ("holdout", "both"):
            h = evaluate_tactics(model, device, depth=args.tactical_depth, suite=TACTICAL_HOLDOUT)
            h["source"] = HOLDOUT_SOURCE
            h["note"] = "final holdout only; never used for training or selection"
            out["tactical_holdout"] = h
        out["duration_s"] = round(time.time() - started, 2)

    text = json.dumps(out, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n")
    # Compact console summary
    print(f"{out['label']}  composite={out['composite']}  lb={out['composite_lb']}  ({out['duration_s']}s)")
    for s in rows:
        print(
            f"  {s['opponent']:10s} n={s['games']:4d} W/D/L={s['wins']}/{s['draws']}/{s['losses']} "
            f"score={s['score']:.4f} CI=[{s['ci_low']:.4f},{s['ci_high']:.4f}] "
            f"elo_rel={s['elo']:+.1f} [{s['elo_ci_low']:+.1f},{s['elo_ci_high']:+.1f}] "
            f"plycap={s['ply_cap_rate']:.2f} mate={s['checkmate_rate']:.2f} plies={s['avg_plies']:.1f}"
        )
    if out.get("duel"):
        d = out["duel"]
        print(
            f"  duel vs {d.get('label_b')}: score={d['score']:.4f} "
            f"CI=[{d['ci_low']:.4f},{d['ci_high']:.4f}] W/D/L={d['wins']}/{d['draws']}/{d['losses']} "
            f"avg_plies={d['avg_plies']:.1f}"
        )
    if out.get("tactical_dev"):
        print("  tactics_dev", out["tactical_dev"]["summary"])
    if out.get("tactical_holdout"):
        print("  tactics_holdout", out["tactical_holdout"]["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
