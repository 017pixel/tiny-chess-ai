"""Evaluation harness for 8x8 chess: fixed anchors, checkpoint duels and scores."""

from __future__ import annotations

import time
from typing import Optional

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


def _elo_from_score(score: float, games: int) -> float:
    import math
    if games <= 0:
        return 0.0
    eps = 0.5 / games
    s = min(max(score, eps), 1.0 - eps)
    return float(-400.0 * math.log10(1.0 / s - 1.0))


def _wilson_interval(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    import math
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _summarize(records: list[dict], perspective: str) -> dict:
    wins = draws = losses = 0
    color = {
        "white": {"wins": 0, "draws": 0, "losses": 0},
        "black": {"wins": 0, "draws": 0, "losses": 0},
    }
    plies = []
    for rec in records:
        is_white = rec["white_agent"] == perspective
        res = rec["result"]
        plies.append(rec["plies"])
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
    games = len(records)
    score = (wins + 0.5 * draws) / games if games else 0.0
    ci_low, ci_high = _wilson_interval(wins + 0.5 * draws, games)
    return {
        "games": games, "wins": wins, "draws": draws, "losses": losses,
        "score": float(score), "elo": _elo_from_score(score, games),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "avg_plies": float(np.mean(plies)) if plies else 0.0,
        "by_color": color,
    }


def evaluate_vs_opponent(
    model: ChessNet, opponent: str, games: int, seed: int, device: torch.device,
    max_plies: int = 0, stop_fn=None,
):
    runner = MatchRunner(device)
    policy = NetPolicy(model, device)
    learner = AgentSlot(kind="learner", label="learner", policy_id="learner")
    opp = AgentSlot(kind=opponent, label=opponent, baseline=opponent)
    specs: list[tuple[AgentSlot, AgentSlot]] = []
    for i in range(games):
        if i % 2 == 0:
            specs.append((learner, opp))
        else:
            specs.append((opp, learner))
    records = runner.run(
        {"learner": policy}, specs, run_id="eval", iteration=0, max_plies=max_plies, stop_fn=stop_fn,
    )
    if records is None:
        return None
    summary = _summarize(records, "learner")
    summary["opponent"] = opponent
    summary["seed"] = seed
    return summary


def _insert_eval(db: Database, run_id: str, checkpoint_id: Optional[str], iteration: int, summary: dict) -> None:
    detail = {
        "by_color": summary["by_color"],
        "seed": summary.get("seed"),
        "elo_low": _elo_from_score(summary["ci_low"], summary["games"]) if summary["games"] else 0.0,
        "elo_high": _elo_from_score(summary["ci_high"], summary["games"]) if summary["games"] else 0.0,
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
        summary = evaluate_vs_opponent(
            model, opponent, games, cfg.seed + idx * 1000 + iteration, device,
            max_plies=max_plies, stop_fn=stop_fn,
        )
        if summary is None:
            break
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
    """Conservative composite using each anchor's Wilson lower bound.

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
):
    runner = MatchRunner(device)
    pol_a = NetPolicy(model_a, device)
    pol_b = NetPolicy(model_b, device)
    slot_a = AgentSlot(kind="checkpoint", label=label_a, policy_id="a")
    slot_b = AgentSlot(kind="checkpoint", label=label_b, policy_id="b")
    specs: list[tuple[AgentSlot, AgentSlot]] = []
    for i in range(games):
        if i % 2 == 0:
            specs.append((slot_a, slot_b))
        else:
            specs.append((slot_b, slot_a))
    records = runner.run(
        {"a": pol_a, "b": pol_b}, specs, run_id="duel", iteration=0,
        stochastic=True, temperature=0.8, epsilon=0.03, max_plies=max_plies, stop_fn=stop_fn,
    )
    if records is None:
        return None
    summary = _summarize(records, label_a)
    summary["label_a"] = label_a
    summary["label_b"] = label_b
    summary["seed"] = seed
    return summary


__all__ = [
    "ANCHOR_ORDER", "ANCHOR_LABELS", "ANCHOR_WEIGHTS",
    "evaluate_vs_opponent", "evaluate_suite", "composite_score", "composite_lower_bound",
    "run_duel",
]
