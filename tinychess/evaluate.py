"""Evaluation harness: fixed anchors, checkpoints duels and Elo helpers."""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import torch

from .config import TrainConfig
from .network import TinyChessNet
from .selfplay import AgentSlot, MatchRunner, NetPolicy
from .storage import Database

ANCHOR_ORDER = ["random", "greedy", "minimax_d2", "minimax_d4"]
ANCHOR_LABELS = {
    "random": "Zufall",
    "greedy": "Materialgier",
    "minimax_d2": "Minimax T2",
    "minimax_d4": "Minimax T4",
}
ANCHOR_WEIGHTS = {"random": 0.1, "greedy": 0.3, "minimax_d2": 0.3, "minimax_d4": 0.3}


def elo_from_score(score: float, games: int) -> float:
    if games <= 0:
        return 0.0
    eps = 0.5 / games
    s = min(max(score, eps), 1.0 - eps)
    return float(-400.0 * math.log10(1.0 / s - 1.0))


def wilson_interval(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _summarize(records: list[dict], perspective: str) -> dict:
    """Summarize games from the perspective of agent label `perspective` (white_agent/black_agent)."""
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
        if res == "1/2-1/2":
            draws += 1
            color["white" if is_white else "black"]["draws"] += 1
        elif (res == "1-0" and is_white) or (res == "0-1" and not is_white):
            wins += 1
            color["white" if is_white else "black"]["wins"] += 1
        else:
            losses += 1
            color["white" if is_white else "black"]["losses"] += 1
    games = len(records)
    score = (wins + 0.5 * draws) / games if games else 0.0
    ci_low, ci_high = wilson_interval(wins + 0.5 * draws, games)
    return {
        "games": games, "wins": wins, "draws": draws, "losses": losses,
        "score": float(score), "elo": elo_from_score(score, games),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "avg_plies": float(np.mean(plies)) if plies else 0.0,
        "by_color": color,
    }


def evaluate_vs_opponent(
    model: TinyChessNet, opponent: str, games: int, seed: int, device: torch.device,
) -> dict:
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
    records = runner.run({"learner": policy}, specs, run_id="eval", iteration=0)
    summary = _summarize(records, "learner")
    summary["opponent"] = opponent
    summary["seed"] = seed
    return summary


def _insert_eval(db: Database, run_id: str, checkpoint_id: Optional[str], iteration: int, summary: dict) -> None:
    detail = {
        "by_color": summary["by_color"],
        "seed": summary.get("seed"),
        "elo_low": elo_from_score(summary["ci_low"], summary["games"]) if summary["games"] else 0.0,
        "elo_high": elo_from_score(summary["ci_high"], summary["games"]) if summary["games"] else 0.0,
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
    model: TinyChessNet,
    cfg: TrainConfig,
    run_id: str,
    checkpoint_id: Optional[str],
    iteration: int,
    device: torch.device,
    include_minimax4: bool = True,
) -> list[dict]:
    counts = {
        "random": cfg.eval_games_random,
        "greedy": cfg.eval_games_greedy,
        "minimax_d2": cfg.eval_games_minimax2,
        "minimax_d4": cfg.eval_games_minimax4 if include_minimax4 else 0,
    }
    results = []
    for idx, opponent in enumerate(ANCHOR_ORDER):
        games = counts[opponent]
        if games <= 0:
            continue
        summary = evaluate_vs_opponent(model, opponent, games, cfg.seed + idx * 1000 + iteration, device)
        _insert_eval(db, run_id, checkpoint_id, iteration, summary)
        results.append(summary)
    return results


def composite_score(evals: list[dict]) -> float:
    """Weighted average score across the available anchors (per checkpoint)."""
    total_w = 0.0
    total = 0.0
    for e in evals:
        w = ANCHOR_WEIGHTS.get(e["opponent"], 0.0)
        if w > 0:
            total += w * e["score"]
            total_w += w
    return total / total_w if total_w else 0.0


def run_duel(
    model_a: TinyChessNet,
    label_a: str,
    model_b: TinyChessNet,
    label_b: str,
    games: int,
    device: torch.device,
    seed: int = 123,
) -> dict:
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
    # Deterministic argmax makes two similar policies repeat one drawing line forever.
    # A small amount of sampling plus rare random moves gives informative duels.
    records = runner.run(
        {"a": pol_a, "b": pol_b}, specs, run_id="duel", iteration=0,
        stochastic=True, temperature=0.8, epsilon=0.03,
    )
    summary = _summarize(records, label_a)
    summary["label_a"] = label_a
    summary["label_b"] = label_b
    summary["seed"] = seed
    return summary


def _format_summary(summary: dict) -> dict:
    return {
        "games": summary["games"], "wins": summary["wins"], "draws": summary["draws"],
        "losses": summary["losses"], "score": round(summary["score"], 4),
        "elo": round(summary["elo"], 1), "avg_plies": round(summary["avg_plies"], 2),
        "by_color": summary["by_color"],
        "ci_low": round(summary["ci_low"], 4), "ci_high": round(summary["ci_high"], 4),
    }


__all__ = [
    "ANCHOR_ORDER", "ANCHOR_LABELS", "ANCHOR_WEIGHTS", "elo_from_score", "wilson_interval",
    "evaluate_vs_opponent", "evaluate_suite", "composite_score", "run_duel",
]
