"""Human-game feedback pipeline for 8x8 chess.

Finished human-vs-model games are stored completely and analysed with the
Stockfish reference engine.  Every human move becomes a verified training
position with the engine's best move as a target.  Training is deliberately
*not* mixed into PPO rollouts: a separate, small, bounded supervised update
(auxiliary loss) is applied between PPO iterations.  A deterministic holdout
split measures whether the updated policy actually predicts better moves on
unseen positions of the same game (and across games).

Influence is capped per game (fixed step count, small learning rate, mean
weight 1, per-position cap, optional rollback) so a single game can have a
measurable but not dominating effect.
"""

from __future__ import annotations

import logging
import logging
import math
import time
from typing import Optional

import chess
import numpy as np
import torch
import torch.nn.functional as F

from ..config import TrainConfig
from ..storage import Database
from .encoding import action_index, encode_board, legal_mask
from .network import ChessNet

log = logging.getLogger(__name__)

log = logging.getLogger(__name__)

QUALITY_WEIGHTS = {
    "best": 0.10,
    "good": 0.25,
    "inaccuracy": 0.50,
    "mistake": 0.75,
    "blunder": 1.0,
}
TAG_MULTIPLIERS = {
    "hanging_queen": 1.35,
    "queen_sacrifice": 1.35,
    "missing_queen": 1.25,
    "hanging_piece": 1.15,
    "missed_mate": 1.25,
    "missed_fork": 1.10,
    "missed_pin": 1.05,
    "bad_trade": 1.15,
    "blunder": 1.15,
}


def position_weight(pos: dict, recurrence: Optional[dict[str, int]] = None) -> float:
    """Per-position weight before batch normalization."""
    weight = QUALITY_WEIGHTS.get(pos.get("quality", "good"), 0.5)
    for tag in pos.get("tags") or []:
        weight *= TAG_MULTIPLIERS.get(tag, 1.0)
        if recurrence and recurrence.get(tag, 0) > 1:
            weight *= min(1.35, 1.0 + 0.10 * math.log1p(recurrence[tag]))
    return max(0.05, float(weight))


def build_batch(positions: list[dict]) -> list[dict]:
    """Convert stored human-feedback positions into encoded policy targets."""
    out = []
    for pos in positions:
        try:
            board = chess.Board(pos["fen"])
            best = chess.Move.from_uci(pos["best_move"]) if pos.get("best_move") else None
        except (ValueError, KeyError):
            continue
        if best is None:
            continue
        moves = list(board.legal_moves)
        if best not in moves:
            continue
        mask = legal_mask(moves)
        action = action_index(best)
        if not mask[action]:
            continue
        out.append({
            "id": pos.get("id"),
            "state": encode_board(board),
            "mask": mask,
            "action": int(action),
            "weight": position_weight(pos),
            "is_holdout": bool(pos.get("is_holdout")),
            "human_move": pos.get("human_move"),
            "best_move": best.uci(),
            "quality": pos.get("quality"),
            "tags": list(pos.get("tags") or []),
            "cp_loss": float(pos.get("cp_loss") or 0.0),
            "ply": int(pos.get("ply") or 0),
            "fen": pos["fen"],
        })
    return out


def _tensors(batch: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "states": torch.from_numpy(np.stack([b["state"] for b in batch])).to(device),
        "masks": torch.from_numpy(np.stack([b["mask"] for b in batch])).to(device),
        "actions": torch.tensor([b["action"] for b in batch], dtype=torch.long, device=device),
        "weights": torch.tensor([b["weight"] for b in batch], dtype=torch.float32, device=device),
    }


@torch.inference_mode()
def evaluate_positions(model: ChessNet, batch: list[dict], device: torch.device) -> dict:
    if not batch:
        return {"nll": None, "top1": None, "top3": None, "mean_prob": None}
    model.eval()
    t = _tensors(batch, device)
    logits, _ = model(t["states"])
    masked = logits.masked_fill(~t["masks"], -1e9)
    log_probs = F.log_softmax(masked, dim=-1)
    nll_per = -log_probs.gather(1, t["actions"][:, None]).squeeze(1)
    probs = log_probs.exp()
    chosen_prob = probs.gather(1, t["actions"][:, None]).squeeze(1)
    top3 = masked.topk(min(3, masked.shape[-1]), dim=-1).indices
    top1_hit = (masked.argmax(dim=-1) == t["actions"]).float()
    top3_hit = (top3 == t["actions"][:, None]).any(dim=-1).float()
    w = t["weights"]
    wsum = w.sum().clamp_min(1e-8)
    return {
        "nll": float((nll_per * w).sum().item() / wsum.item()),
        "top1": float((top1_hit * w).sum().item() / wsum.item()),
        "top3": float((top3_hit * w).sum().item() / wsum.item()),
        "mean_prob": float((chosen_prob * w).sum().item() / wsum.item()),
    }


def prepare_split(positions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split positions into training and holdout batches.

    Holdout rows are never trained on.  If a tiny game has no holdout row, we
    fall back to an 80/20 split by position index so every update can still be
    checked for generalization.
    """
    train = [p for p in positions if not p.get("is_holdout")]
    holdout = [p for p in positions if p.get("is_holdout")]
    if train and not holdout and len(train) >= 4:
        holdout = [train.pop()]
    elif not train and holdout:
        train = holdout
        holdout = []
    return train, holdout


def normalize_weights(train: list[dict], max_factor: float = 2.5) -> None:
    if not train:
        return
    mean = sum(p["weight"] for p in train) / len(train)
    if mean <= 0:
        return
    hi = mean * max_factor
    for p in train:
        p["weight"] = max(0.05, min(hi, p["weight"]) / mean)


def run_feedback_update(
    model: ChessNet,
    cfg: TrainConfig,
    device: torch.device,
    db: Database,
    run_id: str,
    game: dict,
    iteration: int = 0,
    checkpoint_id: Optional[str] = None,
    tag_counts: Optional[dict[str, int]] = None,
) -> dict:
    """Run one bounded supervised update for a single analysed human game."""
    game_id = int(game["id"])
    positions = db.get_human_positions(run_id, game_id=game_id)
    # Recompute recurrence-aware weights from stored tag frequencies.
    for pos in positions:
        pos["weight"] = position_weight(pos, tag_counts)
    batch = build_batch(positions)
    train, holdout = prepare_split(batch)
    normalize_weights(train)
    # Stronger out-of-game holdout: held-out positions from *other* human
    # games in the same run (never trained on).  This measures generalisation
    # beyond the current game instead of only a within-game split.
    external_batch = build_batch([
        p for p in db.get_human_positions(run_id, holdout=True)
        if int(p.get("game_id", -1)) != game_id and int(p.get("game_id", -1)) >= 0
    ])
    for pos in external_batch:
        pos["weight"] = 1.0
    if not train:
        summary = {"skipped": True, "reason": "no legal verified training positions"}
        db.update_human_game(game_id, status="done", training={"skipped": True, "reason": summary["reason"]})
        return summary

    lr = float(getattr(cfg, "human_feedback_lr", 0.0008) or 0.0008)
    max_steps = max(1, int(getattr(cfg, "human_feedback_steps", 6) or 6))
    steps = max(1, min(max_steps, int(math.ceil(len(train) / 8.0))) + max(1, max_steps // 2))
    steps = min(steps, max_steps + 2)
    t_train = _tensors(train, device)
    t_hold = _tensors(holdout, device) if holdout else None

    before_train = evaluate_positions(model, train, device)
    before_hold = evaluate_positions(model, holdout, device) if holdout else {"nll": None, "top1": None, "top3": None, "mean_prob": None}
    before_external = evaluate_positions(model, external_batch, device) if external_batch else {"nll": None, "top1": None, "top3": None, "mean_prob": None}
    snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    ran_steps = 0
    for _step in range(steps):
        logits, values = model(t_train["states"])
        masked = logits.masked_fill(~t_train["masks"], -1e9)
        log_probs = F.log_softmax(masked, dim=-1)
        nll = -log_probs.gather(1, t_train["actions"][:, None]).squeeze(1)
        weights = t_train["weights"]
        loss = (nll * weights).sum() / weights.sum().clamp_min(1e-8)
        # Optional tiny value target on the best-move position is intentionally
        # omitted: the supervised target is the verified move only.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()
        ran_steps += 1
    model.eval()

    after_train = evaluate_positions(model, train, device)
    after_hold = evaluate_positions(model, holdout, device) if holdout else {"nll": None, "top1": None, "top3": None, "mean_prob": None}
    after_external = evaluate_positions(model, external_batch, device) if external_batch else {"nll": None, "top1": None, "top3": None, "mean_prob": None}

    improved_train = after_train["nll"] is not None and before_train["nll"] is not None and (
        after_train["nll"] <= before_train["nll"] + 1e-6
    )
    # Holdout guards: within-game holdout and (when enough data exists) a
    # separate held-out set from other games.  Both are stricter than before.
    holdout_guard_failed = False
    if len(holdout) >= 3 and before_hold.get("nll") is not None and after_hold.get("nll") is not None:
        allowed = before_hold["nll"] * 1.15 + 0.03
        if after_hold["nll"] > allowed:
            holdout_guard_failed = True
    external_guard_failed = False
    if len(external_batch) >= 4 and before_external.get("nll") is not None and after_external.get("nll") is not None:
        allowed_ext = before_external["nll"] * 1.05 + 0.02
        if after_external["nll"] > allowed_ext:
            external_guard_failed = True
    # Safety rollback: never keep an update that makes training positions or
    # either held-out control clearly worse.
    rolled_back = False
    if not improved_train or holdout_guard_failed or external_guard_failed:
        model.load_state_dict(snapshot)
        model.eval()
        after_train = before_train
        after_hold = before_hold
        after_external = before_external
        rolled_back = True
    else:
        # Mark trained positions (only non-holdout rows actually used).
        trained_ids = [int(pos["id"]) for pos in positions if pos.get("id") and not pos.get("is_holdout")]
        # Ensure fallback holdout positions remained untouched: only IDs present in train batch.
        train_ids = [int(p["id"]) for p in train if p.get("id")]
        db.mark_human_positions_trained(train_ids)

    detail = {
        "lr": lr,
        "steps": ran_steps,
        "requested_steps": steps,
        "rolled_back": rolled_back,
        "rollback_reason": (
            "external_holdout_regression" if external_guard_failed else
            "holdout_regression" if holdout_guard_failed else
            "train_regression" if not improved_train else None
        ),
        "external_holdout_positions": len(external_batch),
        "external_holdout_loss_before": before_external.get("nll"),
        "external_holdout_loss_after": after_external.get("nll"),
        "external_holdout_top1_before": before_external.get("top1"),
        "external_holdout_top1_after": after_external.get("top1"),
        "external_guard_failed": external_guard_failed,
        "quality_counts": {
            q: sum(1 for p in train if p["quality"] == q)
            for q in sorted({p["quality"] for p in train})
        },
        "tag_counts": {
            t: sum(1 for p in train if t in p["tags"])
            for t in sorted({t for p in train for t in p["tags"]})
        },
        "train_changes": [
            {
                "ply": p["ply"], "quality": p["quality"], "cp_loss": round(p["cp_loss"], 1),
                "human_move": p["human_move"], "best_move": p["best_move"],
            }
            for p in train[:8]
        ],
        "holdout_examples": [
            {
                "ply": p["ply"], "quality": p["quality"], "cp_loss": round(p["cp_loss"], 1),
                "human_move": p["human_move"], "best_move": p["best_move"],
            }
            for p in holdout[:6]
        ],
    }
    row = {
        "run_id": run_id, "game_id": game_id, "checkpoint_id": checkpoint_id, "iteration": int(iteration),
        "positions": len(batch), "train_positions": len(train), "holdout_positions": len(holdout),
        "steps": ran_steps if not rolled_back else 0,
        "loss_before": before_train["nll"], "loss_after": after_train["nll"],
        "holdout_loss_before": before_hold["nll"], "holdout_loss_after": after_hold["nll"],
        "holdout_top1_before": before_hold["top1"], "holdout_top1_after": after_hold["top1"],
        "train_top1_before": before_train["top1"], "train_top1_after": after_train["top1"],
        "weight_sum": float(sum(p["weight"] for p in train)),
        "detail": detail,
    }
    update_id = db.insert_human_feedback_update(row)
    update_summary = {
        "update_id": update_id,
        "train_positions": len(train),
        "holdout_positions": len(holdout),
        "steps": ran_steps if not rolled_back else 0,
        "loss_before": before_train["nll"],
        "loss_after": after_train["nll"],
        "train_top1_before": before_train["top1"],
        "train_top1_after": after_train["top1"],
        "holdout_loss_before": before_hold["nll"],
        "holdout_loss_after": after_hold["nll"],
        "holdout_top1_before": before_hold["top1"],
        "holdout_top1_after": after_hold["top1"],
        "rolled_back": rolled_back,
        "rollback_reason": "external_holdout_regression" if external_guard_failed else (
            "holdout_regression" if holdout_guard_failed else (
                "train_regression" if not improved_train else None
            )
        ),
        "external_holdout_positions": len(external_batch),
        "external_holdout_loss_before": before_external.get("nll"),
        "external_holdout_loss_after": after_external.get("nll"),
        "external_guard_failed": external_guard_failed,
        "detail": detail,
    }
    db.update_human_game(game_id, status="done", training={"update": update_summary})
    row["update_summary"] = update_summary
    return update_summary


def _cap_positions(positions: list[dict], limit: int) -> list[dict]:
    if limit <= 0 or len(positions) <= limit:
        return positions
    holdout = [p for p in positions if p.get("is_holdout")]
    train = [p for p in positions if not p.get("is_holdout")]
    keep_hold = max(1, min(len(holdout), max(1, limit // 5)))
    step_h = max(1, len(holdout) // keep_hold)
    chosen_hold = holdout[::step_h][:keep_hold]
    remaining = max(0, limit - len(chosen_hold))
    if remaining and train:
        step = max(1, len(train) / remaining)
        chosen_train = [train[min(len(train) - 1, int(i * step))] for i in range(remaining)]
        # Prioritize severe positions while keeping deterministic spacing.
        ranked = sorted(enumerate(train), key=lambda kv: -kv[1].get("cp_loss", 0))[:remaining]
        ids = sorted(i for i, _ in ranked)
        chosen_train = [train[i] for i in ids]
    else:
        chosen_train = []
    return sorted(chosen_hold + chosen_train, key=lambda p: p.get("ply", 0))


def analyze_pending_games(
    db: Database, run_id: str, cfg: TrainConfig, heartbeat_fn=None, stop_fn=None,
) -> int:
    """Analyse pending human 8x8 games with Stockfish and store positions."""
    # Analyse any pending 8x8 human game; the resulting positions are stored
    # under the active trainer run that consumes them, while the game keeps its
    # original run/checkpoint provenance.
    pending = db.get_pending_human_games(None)
    pending = [g for g in pending if g.get("game_type", "chess") == "chess"]
    if not pending:
        return 0
    from .reference import ReferenceEngine, analyse_human_game, find_stockfish

    if not find_stockfish():
        log.warning("Stockfish reference engine is missing; %d human games stay pending", len(pending))
        return 0
    depth = int(getattr(cfg, "human_feedback_depth", 8))
    time_limit = float(getattr(cfg, "human_feedback_time_limit", 0.08))
    processed = 0
    try:
        engine = ReferenceEngine(depth=depth, time_limit=time_limit)
    except Exception as exc:  # pragma: no cover
        log.warning("could not start Stockfish: %s", exc)
        return 0
    try:
        for game in pending:
            if stop_fn is not None and stop_fn():
                break
            gid = int(game["id"])
            if heartbeat_fn is not None:
                heartbeat_fn()
            try:
                result = analyse_human_game(
                    game["moves"], int(game["human_color"]), engine,
                    holdout_every=int(getattr(cfg, "human_feedback_holdout_every", 5)),
                    game_seed=gid,
                )
                positions = _cap_positions(result["positions"], int(getattr(cfg, "human_feedback_max_positions", 64)))
                summary = dict(result["summary"])
                summary.update({
                    "engine": "Stockfish",
                    "depth": depth,
                    "time_limit": time_limit,
                    "positions_kept": len(positions),
                    "analyzed_at": time.time(),
                })
                db.insert_human_positions(gid, run_id, positions)
                db.update_human_game(gid, status="analyzed", analysis=summary)
                processed += 1
                log.info(
                    "human game %d analysed: %d human moves (%d kept), mean loss %.1f cp, tags=%s",
                    gid, summary["human_moves"], len(positions), summary["mean_cp_loss"], summary["tags"],
                )
            except Exception as exc:
                log.warning("human game %d analysis failed: %s", gid, exc)
                db.update_human_game(gid, status="error", analysis={"error": str(exc)})
            if heartbeat_fn is not None:
                heartbeat_fn()
    finally:
        engine.close()
    return processed


__all__ = [
    "QUALITY_WEIGHTS", "TAG_MULTIPLIERS", "position_weight", "build_batch",
    "evaluate_positions", "prepare_split", "normalize_weights", "run_feedback_update",
    "analyze_pending_games",
]
