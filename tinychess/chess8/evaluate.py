"""Evaluation harness for 8x8 chess: fixed anchors, checkpoint duels and scores."""

from __future__ import annotations

import math
import time
from typing import Optional

import chess
import numpy as np
import torch

from ..config import TrainConfig
from ..storage import Database
from .network import ChessNet
from .selfplay import AgentSlot, MatchRunner, NetPolicy

ANCHOR_ORDER = ["random", "greedy", "minimax_d2", "minimax_d3"]
ANCHOR_LABELS = {
    "random": "Zufall",
    "greedy": "Materialgier",
    "minimax_d2": "Minimax T2",
    "minimax_d3": "Minimax T3",
}
ANCHOR_WEIGHTS = {"random": 0.15, "greedy": 0.25, "minimax_d2": 0.3, "minimax_d3": 0.3}

# Fixed, diverse opening lines.  Every evaluation pair starts from the same
# position with colours swapped; the positions are independent of training
# and are never altered between checkpoints.
OPENING_LINES: list[list[str]] = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],              # Italian
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],              # Ruy Lopez
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"],              # Scotch
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"],  # Najdorf
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6"],  # Dragon
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"],              # French
    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5"],  # Caro-Kann
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],              # QGD
    ["d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6", "e2e3", "e7e6"],  # QGA
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6"],  # KID
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8"],  # Nimzo
    ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6"],              # English
    ["g1f3", "d7d5", "c2c4", "e7e6"],                              # Reti
    ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "e7e6"],              # London
    ["d2d4", "g8f6", "c2c4", "e7e6", "g2g3", "d7d5", "f1g2", "c7c5"],  # Catalan
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5"],  # Grunfeld
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6"],              # Slav
    ["e2e4", "e7e5", "b1c3", "g8f6", "f2f4", "d7d5"],              # Vienna
    ["e2e4", "e7e5", "f2f4", "e5f4", "g1f3", "g7g5"],              # King's Gambit
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4", "c5b4"],  # Evans
    ["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6"],              # Pirc
    ["e2e4", "g7g6", "d2d4", "f8g7", "b1c3", "d7d6"],              # Modern
    ["e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6"],              # Alekhine
    ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"],              # Scandinavian
    ["e2e4", "e7e5", "g1f3", "b8c6", "b1c3", "g8f6"],              # Four Knights
    ["e2e4", "e7e5", "f1c4", "g8f6", "d2d3", "b8c6"],              # Bishop's Opening
    ["e2e4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6"],              # Closed Sicilian
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1d2", "g8f6"],              # Tarrasch French
    ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "e7e6"],              # Benoni
    ["d2d4", "f7f5", "c2c4", "g8f6", "b1c3", "e7e6"],              # Dutch
    ["d2d4", "g8f6", "c1g5", "e7e6", "e2e4", "h7h6"],              # Trompowsky
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "f2f4", "e8g8"],  # Four Pawns KID
]


def _build_openings() -> list[str]:
    out = []
    for line in OPENING_LINES:
        board = chess.Board()
        for uci in line:
            move = chess.Move.from_uci(uci)
            if not board.is_legal(move):
                raise RuntimeError(f"invalid evaluation opening move {uci} in {line}")
            board.push(move)
        out.append(board.fen())
    return out


EVALUATION_OPENINGS = _build_openings()


def _elo_from_score(score: float, games: int) -> float:
    if games <= 0:
        return 0.0
    eps = 0.5 / games
    s = min(max(score, eps), 1.0 - eps)
    return float(-400.0 * math.log10(1.0 / s - 1.0))


def _wilson_interval(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _paired_bootstrap_interval(
    records: list[dict],
    perspective: str,
    seed: int = 123,
    resamples: int = 4000,
) -> tuple[float, float, int]:
    """Cluster bootstrap over opening/colour pairs.

    Consecutive specs form a pair (same opening, colours swapped), identified
    by ``game_index // 2``.  Resampling pairs respects the dependency between
    the two games instead of pretending all games are independent.
    """
    if not records:
        return 0.0, 0.0, 0
    clusters: dict[int, list[float]] = {}
    for idx, rec in enumerate(records):
        is_white = rec["white_agent"] == perspective
        res = rec["result"]
        if res == "1/2-1/2":
            score = 0.5
        elif (res == "1-0" and is_white) or (res == "0-1" and not is_white):
            score = 1.0
        else:
            score = 0.0
        key = int(rec.get("game_index", idx)) // 2
        clusters.setdefault(key, []).append(score)
    cluster_scores = [float(np.mean(v)) for _, v in sorted(clusters.items())]
    if len(cluster_scores) < 2:
        return 0.0, 1.0, len(cluster_scores)
    arr = np.asarray(cluster_scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(arr), size=(resamples, len(arr)))
    means = arr[draws].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(max(0.0, lo)), float(min(1.0, hi)), len(cluster_scores)


def _summarize(records: list[dict], perspective: str, seed: int = 123) -> dict:
    wins = draws = losses = 0
    color = {
        "white": {"wins": 0, "draws": 0, "losses": 0},
        "black": {"wins": 0, "draws": 0, "losses": 0},
    }
    plies = []
    terminations: dict[str, int] = {}
    for rec in records:
        is_white = rec["white_agent"] == perspective
        res = rec["result"]
        plies.append(rec["plies"])
        terminations[rec["termination"]] = terminations.get(rec["termination"], 0) + 1
        side = "white" if is_white else "black"
        if res == "1/2-1/2":
            draws += 1
            color[side]["draws"] += 1
        elif (res == "1-0" and is_white) or (res == "0-1" and not is_white):
            wins += 1
            color[side]["wins"] += 1
        else:
            losses += 1
            color[side]["losses"] += 1
    for side in color.values():
        n_side = side["wins"] + side["draws"] + side["losses"]
        side["score"] = (side["wins"] + 0.5 * side["draws"]) / n_side if n_side else 0.0
    games = len(records)
    score = (wins + 0.5 * draws) / games if games else 0.0
    ply_cap_draws = terminations.get("ply_cap", 0)
    real_draws = draws - ply_cap_draws
    wilson_low, wilson_high = _wilson_interval(wins + 0.5 * draws, games)
    paired_low, paired_high, pairs = _paired_bootstrap_interval(records, perspective, seed=seed)
    if pairs >= 2:
        # Conservative envelope: paired bootstrap reflects pair correlation,
        # Wilson keeps a finite-sample floor when every pair has the same
        # result (where the bootstrap alone would collapse to zero width).
        ci_low = min(paired_low, wilson_low)
        ci_high = max(paired_high, wilson_high)
    else:
        ci_low, ci_high = wilson_low, wilson_high
    return {
        "games": games, "wins": wins, "draws": draws, "losses": losses,
        "win_rate": wins / games if games else 0.0,
        "loss_rate": losses / games if games else 0.0,
        "score": float(score), "elo": _elo_from_score(score, games),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "wilson_low": float(wilson_low), "wilson_high": float(wilson_high),
        "paired_ci_low": float(paired_low), "paired_ci_high": float(paired_high),
        "paired_clusters": int(pairs),
        "elo_ci_low": float(_elo_from_score(ci_low, games)) if games else 0.0,
        "elo_ci_high": float(_elo_from_score(ci_high, games)) if games else 0.0,
        "avg_plies": float(np.mean(plies)) if plies else 0.0,
        "by_color": color,
        "terminations": terminations,
        "ply_cap_rate": ply_cap_draws / games if games else 0.0,
        "ply_cap_draws": ply_cap_draws,
        "real_draws": real_draws,
        "real_draw_rate": real_draws / games if games else 0.0,
        "checkmate_rate": terminations.get("checkmate", 0) / games if games else 0.0,
        "draw_rate": draws / games if games else 0.0,
        "decisive_rate": (wins + losses) / games if games else 0.0,
    }


def evaluate_vs_opponent(
    model: ChessNet, opponent: str, games: int, seed: int, device: torch.device,
    max_plies: int = 0, stop_fn=None, openings: Optional[list[str]] = None,
):
    runner = MatchRunner(device)
    policy = NetPolicy(model, device)
    learner = AgentSlot(kind="learner", label="learner", policy_id="learner")
    opp = AgentSlot(kind=opponent, label=opponent, baseline=opponent)
    fens = EVALUATION_OPENINGS if openings is None else openings
    specs: list[tuple[AgentSlot, AgentSlot]] = []
    opening_fens: list[Optional[str]] = []
    for i in range(games):
        if i % 2 == 0:
            specs.append((learner, opp))
        else:
            specs.append((opp, learner))
        opening_fens.append(fens[(i // 2) % len(fens)] if fens else None)
    records = runner.run(
        {"learner": policy}, specs, run_id="eval", iteration=0, max_plies=max_plies,
        seed=seed, opening_fens=opening_fens, stop_fn=stop_fn,
    )
    if records is None:
        return None
    summary = _summarize(records, "learner", seed=seed)
    summary["opponent"] = opponent
    summary["seed"] = int(seed)
    summary["opening_count"] = len({f for f in opening_fens if f})
    return summary


def _insert_eval(db: Database, run_id: str, checkpoint_id: Optional[str], iteration: int, summary: dict) -> None:
    detail = {
        "by_color": summary["by_color"],
        "seed": summary.get("seed"),
        "terminations": summary.get("terminations"),
        "ply_cap_rate": summary.get("ply_cap_rate"),
        "ply_cap_draws": summary.get("ply_cap_draws"),
        "real_draws": summary.get("real_draws"),
        "real_draw_rate": summary.get("real_draw_rate"),
        "win_rate": summary.get("win_rate"),
        "checkmate_rate": summary.get("checkmate_rate"),
        "draw_rate": summary.get("draw_rate"),
        "decisive_rate": summary.get("decisive_rate"),
        "paired_ci_low": summary.get("paired_ci_low"),
        "paired_ci_high": summary.get("paired_ci_high"),
        "wilson_low": summary.get("wilson_low"),
        "wilson_high": summary.get("wilson_high"),
        "elo_low": _elo_from_score(summary["ci_low"], summary["games"]) if summary["games"] else 0.0,
        "elo_high": _elo_from_score(summary["ci_high"], summary["games"]) if summary["games"] else 0.0,
        "opening_count": summary.get("opening_count"),
        "pairing": "same opening, colours swapped; fixed seeds per anchor",
    }
    db.insert_eval_result({
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "iteration": iteration,
        "opponent": summary["opponent"],
        "games": summary["games"],
        "wins": summary["wins"],
        "draws": summary["draws"],
        "losses": summary["losses"],
        "score": round(summary["score"], 6),
        "elo": round(summary["elo"], 2),
        "ci_low": round(summary["ci_low"], 6),
        "ci_high": round(summary["ci_high"], 6),
        "avg_plies": round(summary["avg_plies"], 3),
        "detail": detail,
        "created_at": time.time(),
    })


def evaluate_suite(
    db: Database,
    model: ChessNet,
    cfg: TrainConfig,
    run_id: str,
    checkpoint_id: Optional[str],
    iteration: int,
    device: torch.device,
    include_minimax3: bool = True,
    stop_fn=None,
) -> list[dict]:
    counts = {
        "random": cfg.eval_games_random,
        "greedy": cfg.eval_games_greedy,
        "minimax_d2": cfg.eval_games_minimax2,
        "minimax_d3": cfg.eval_games_minimax4 if include_minimax3 else 0,
    }
    max_plies = int(getattr(cfg, "max_plies", 0) or 0)
    results = []
    for idx, opponent in enumerate(ANCHOR_ORDER):
        games = counts[opponent]
        if games <= 0:
            continue
        if stop_fn is not None and stop_fn():
            break
        # Fixed seeds per anchor independent of iteration: all checkpoints face
        # the identical opening/colour pairs and opponent streams.
        summary = evaluate_vs_opponent(
            model, opponent, games, int(cfg.seed) + idx * 1000, device,
            max_plies=max_plies, stop_fn=stop_fn,
        )
        if summary is None:
            break
        summary["opponent"] = opponent
        _insert_eval(db, run_id, checkpoint_id, iteration, summary)
        results.append(summary)
    return results


def composite_score(evals: list[dict]) -> float:
    total_w = 0.0
    total = 0.0
    for e in evals:
        w = ANCHOR_WEIGHTS.get(e["opponent"], 0.0)
        if w > 0:
            total += w * e["score"]
            total_w += w
    return total / total_w if total_w else 0.0


def composite_lower_bound(evals: list[dict]) -> float:
    """Conservative composite using each anchor's lower confidence bound.

    Used for stable best-checkpoint selection so a single lucky evaluation
    with tiny samples cannot crown a checkpoint.
    """
    total_w = 0.0
    total = 0.0
    for e in evals:
        w = ANCHOR_WEIGHTS.get(e["opponent"], 0.0)
        if w <= 0:
            continue
        low = e.get("ci_low")
        if low is None:
            low = max(0.0, float(e.get("score", 0.0)))
        total += w * float(low)
        total_w += w
    return total / total_w if total_w else 0.0


def run_duel(
    model_a: ChessNet,
    label_a: str,
    model_b: ChessNet,
    label_b: str,
    games: int,
    device: torch.device,
    seed: int = 123,
    max_plies: int = 0,
    stop_fn=None,
    openings: Optional[list[str]] = None,
    stochastic: bool = False,
):
    runner = MatchRunner(device)
    pol_a = NetPolicy(model_a, device)
    pol_b = NetPolicy(model_b, device)
    slot_a = AgentSlot(kind="checkpoint", label=label_a, policy_id="a")
    slot_b = AgentSlot(kind="checkpoint", label=label_b, policy_id="b")
    fens = EVALUATION_OPENINGS if openings is None else openings
    specs: list[tuple[AgentSlot, AgentSlot]] = []
    opening_fens: list[Optional[str]] = []
    for i in range(games):
        if i % 2 == 0:
            specs.append((slot_a, slot_b))
        else:
            specs.append((slot_b, slot_a))
        opening_fens.append(fens[(i // 2) % len(fens)] if fens else None)
    records = runner.run(
        {"a": pol_a, "b": pol_b}, specs, run_id="duel", iteration=0,
        stochastic=stochastic, temperature=0.8, epsilon=0.03 if stochastic else 0.0,
        max_plies=max_plies, seed=seed, opening_fens=opening_fens, stop_fn=stop_fn,
    )
    if records is None:
        return None
    summary = _summarize(records, label_a, seed=seed)
    summary["label_a"] = label_a
    summary["label_b"] = label_b
    summary["seed"] = seed
    return summary


__all__ = [
    "ANCHOR_ORDER", "ANCHOR_LABELS", "ANCHOR_WEIGHTS", "EVALUATION_OPENINGS",
    "OPENING_LINES", "evaluate_vs_opponent", "evaluate_suite", "composite_score",
    "composite_lower_bound", "run_duel",
]
