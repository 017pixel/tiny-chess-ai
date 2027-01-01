"""Adaptive tactical-start curriculum for 8x8 PPO.

Training only: positions are legal solver-to-move starts taken from the
train split of the persistent Lichess puzzle manifest (never dev/final) plus
the elementary endgame/mate starts from ``curriculum.py``.  The policy never
receives the puzzle solution; opponent replies happen through the normal PPO
self-play/snapshot/baseline mix and the true game outcome is the PPO return.

The scheduler advances only on development-set checks (two consecutive checks
above the solve-rate threshold by default) and reinforces easier stages after
a regression.  Normal full games remain the majority (default 70/30).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import chess
import numpy as np
import torch

from .curriculum import ALL_START_FENS

STAGE0_MOTIFS = ("mate_in_1", "hanging_piece", "endgame")
STAGE1_MOTIFS = ("mate_in_2", "fork", "pin_skewer", "sacrifice_deflection", "control")
DEFAULT_ADVANCE_RATE = 0.80
DEFAULT_REGRESSION_RATE = 0.50
DEFAULT_ADVANCE_CHECKS = 2


def canonical_fen4(fen: str) -> str:
    return " ".join(str(fen).split()[:4])


def _valid_start(fen: str) -> bool:
    try:
        board = chess.Board(fen)
    except Exception:
        return False
    if not board.is_valid() or not list(board.legal_moves):
        return False
    if board.is_game_over(claim_draw=True):
        return False
    return True


def load_puzzle_pool(path: str | Path) -> list[dict]:
    """Load a JSONL/JSONL.GZ puzzle pool with validated solver starts."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    opener = gzip.open if p.suffix == ".gz" else open
    out: list[dict] = []
    seen: set[str] = set()
    with opener(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fen = rec.get("fen_after_setup")
            user_moves = rec.get("user_moves") or []
            if not fen or not user_moves or not _valid_start(fen):
                continue
            key = canonical_fen4(fen)
            if key in seen:
                continue
            # Verify the stored first solver move is legal; later moves are
            # applied only when evaluating the dev sequence.
            try:
                board = chess.Board(fen)
                first = chess.Move.from_uci(user_moves[0])
                if not board.is_legal(first):
                    continue
            except Exception:
                continue
            seen.add(key)
            rec = dict(rec)
            rec["fen_after_setup"] = board.fen()
            rec["canonical_fen4"] = key
            out.append(rec)
    return out


def build_stage_pools(records: Iterable[dict]) -> dict[int, list[dict]]:
    """Assign training records to elementary (0) and advanced (1) stages."""
    stage0: list[dict] = []
    stage1: list[dict] = []
    seen: set[str] = set()
    # Elementary synthetic starts from the earlier curriculum (still disjoint
    # from all test/eval suites, checked by the existing suite tests).
    for fen in ALL_START_FENS:
        if _valid_start(fen):
            key = canonical_fen4(fen)
            if key not in seen:
                seen.add(key)
                stage0.append({"fen": chess.Board(fen).fen(), "motif": "elementary", "source": "curriculum.py"})
    for rec in records:
        motif = str(rec.get("motif") or "control")
        fen = rec.get("fen_after_setup")
        if not fen or not _valid_start(fen):
            continue
        key = canonical_fen4(fen)
        if key in seen:
            continue
        seen.add(key)
        item = {
            "fen": chess.Board(fen).fen(),
            "motif": motif,
            "puzzle_id": rec.get("puzzle_id"),
            "rating": rec.get("rating"),
        }
        if motif in STAGE0_MOTIFS:
            stage0.append(item)
        elif motif in STAGE1_MOTIFS:
            stage1.append(item)
    pools: dict[int, list[dict]] = {0: stage0}
    if stage1:
        pools[1] = stage1
    return pools


@dataclass
class CurriculumState:
    stage_index: int = 0
    consecutive_success: int = 0
    reinforce_old: bool = False
    last_dev_rate: Optional[float] = None
    last_dev_solved: int = 0
    last_dev_total: int = 0
    dev_checks: int = 0
    history: list[dict] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = []


class AdaptiveCurriculum:
    """Stage scheduler and PPO start-mix builder."""

    def __init__(
        self,
        stage_pools: dict[int, list[dict]],
        dev_puzzles: Optional[list[dict]] = None,
        *,
        regular_start_fens: Optional[list[str]] = None,
        fraction: float = 0.30,
        advance_rate: float = DEFAULT_ADVANCE_RATE,
        regression_rate: float = DEFAULT_REGRESSION_RATE,
        advance_checks: int = DEFAULT_ADVANCE_CHECKS,
    ):
        self.stage_keys = sorted(k for k, v in stage_pools.items() if v)
        if not self.stage_keys:
            raise ValueError("tactical curriculum needs at least one non-empty stage")
        self.stage_pools = {k: list(stage_pools[k]) for k in self.stage_keys}
        self.dev_puzzles = list(dev_puzzles or [])
        self.regular_start_fens = list(regular_start_fens or [])
        self.fraction = min(max(float(fraction), 0.0), 0.5)
        self.advance_rate = float(advance_rate)
        self.regression_rate = float(regression_rate)
        self.advance_checks = max(1, int(advance_checks))
        self.state = CurriculumState()

    # ---------------- state persistence ----------------
    def state_dict(self) -> dict:
        self.state.stage_index = min(self.state.stage_index, len(self.stage_keys) - 1)
        return {
            "stage_index": self.state.stage_index,
            "stage_key": self.stage_keys[self.state.stage_index],
            "consecutive_success": self.state.consecutive_success,
            "reinforce_old": self.state.reinforce_old,
            "last_dev_rate": self.state.last_dev_rate,
            "last_dev_solved": self.state.last_dev_solved,
            "last_dev_total": self.state.last_dev_total,
            "dev_checks": self.state.dev_checks,
            "history": list(self.state.history[-20:]),
        }

    def load_state(self, payload: Optional[dict]) -> None:
        if not payload:
            return
        stage_index = int(payload.get("stage_index", 0))
        self.state = CurriculumState(
            stage_index=min(max(stage_index, 0), len(self.stage_keys) - 1),
            consecutive_success=int(payload.get("consecutive_success", 0)),
            reinforce_old=bool(payload.get("reinforce_old", False)),
            last_dev_rate=payload.get("last_dev_rate"),
            last_dev_solved=int(payload.get("last_dev_solved", 0)),
            last_dev_total=int(payload.get("last_dev_total", 0)),
            dev_checks=int(payload.get("dev_checks", 0)),
            history=list(payload.get("history") or []),
        )

    @property
    def current_stage(self) -> int:
        return self.stage_keys[self.state.stage_index]

    # ---------------- scheduler ----------------
    def record_dev_check(self, solved: int, total: int) -> dict:
        if total <= 0:
            raise ValueError("development check needs at least one puzzle")
        solved = max(0, min(int(solved), int(total)))
        rate = solved / total
        self.state.dev_checks += 1
        self.state.last_dev_rate = rate
        self.state.last_dev_solved = solved
        self.state.last_dev_total = total
        advanced = False
        reinforced = False
        if rate > self.advance_rate:
            self.state.consecutive_success += 1
            if (
                self.state.consecutive_success >= self.advance_checks
                and self.state.stage_index + 1 < len(self.stage_keys)
            ):
                self.state.stage_index += 1
                self.state.consecutive_success = 0
                self.state.reinforce_old = False
                advanced = True
        else:
            self.state.consecutive_success = 0
            if rate < self.regression_rate:
                self.state.reinforce_old = True
                reinforced = True
        entry = {
            "check": self.state.dev_checks,
            "solved": solved,
            "total": total,
            "rate": round(rate, 6),
            "stage_index": self.state.stage_index,
            "advanced": advanced,
            "reinforced": reinforced,
            "reinforce_old": self.state.reinforce_old,
        }
        self.state.history.append(entry)
        self.state.history = self.state.history[-20:]
        return entry

    # ---------------- mix ----------------
    def start_weights(self) -> dict[str, float]:
        idx = self.state.stage_index
        current_key = self.stage_keys[idx]
        weights: dict[str, float] = {}
        current_items = self.stage_pools[current_key]
        current_weight = 1.0
        if idx > 0:
            previous_key = self.stage_keys[idx - 1]
            previous_items = self.stage_pools[previous_key]
            previous_weight = 3.0 if self.state.reinforce_old else 1.0
            if self.state.reinforce_old:
                current_weight = 1.0
            else:
                current_weight = 3.0
            for item in previous_items:
                weights[item["fen"]] = weights.get(item["fen"], 0.0) + previous_weight / len(previous_items)
            for item in current_items:
                weights[item["fen"]] = weights.get(item["fen"], 0.0) + current_weight / len(current_items)
        else:
            for item in current_items:
                weights[item["fen"]] = weights.get(item["fen"], 0.0) + 1.0 / len(current_items)
        total = sum(weights.values()) or 1.0
        return {fen: weight / total for fen, weight in weights.items()}

    def mix(
        self,
        *,
        baseline_prob: float = 0.35,
        self_play_prob: float = 0.30,
        baseline_weights: Optional[dict[str, float]] = None,
    ) -> dict:
        weights = self.start_weights()
        return {
            "tactical_curriculum": True,
            "stage_key": self.current_stage,
            "regular_start_prob": 1.0 - self.fraction,
            "start_fen_prob": self.fraction,
            "regular_start_fens": list(self.regular_start_fens),
            "regular_color_pairs": True,
            "solver_to_move": True,
            "start_fens": list(weights.keys()),
            "start_fen_weights": weights,
            "baseline_prob": float(baseline_prob),
            "self_play_prob": float(self_play_prob),
            "baseline_weights": dict(baseline_weights or {"random": 0.5, "greedy": 0.5}),
        }


def regular_control_mix(
    *,
    baseline_prob: float = 0.35,
    self_play_prob: float = 0.30,
    baseline_weights: Optional[dict[str, float]] = None,
    regular_start_fens: Optional[list[str]] = None,
) -> dict:
    """Matched control mix: identical opponents, 100% regular coloured pairs."""
    return {
        "tactical_curriculum": False,
        "regular_start_prob": 1.0,
        "start_fen_prob": 0.0,
        "regular_start_fens": list(regular_start_fens or []),
        "regular_color_pairs": True,
        "solver_to_move": False,
        "start_fens": [],
        "start_fen_weights": {},
        "baseline_prob": float(baseline_prob),
        "self_play_prob": float(self_play_prob),
        "baseline_weights": dict(baseline_weights or {"random": 0.5, "greedy": 0.5}),
    }


def load_curriculum(
    train_pool_path: str | Path,
    dev_pool_path: Optional[str | Path] = None,
    *,
    regular_start_fens: Optional[list[str]] = None,
    fraction: float = 0.30,
) -> AdaptiveCurriculum:
    records = load_puzzle_pool(train_pool_path)
    stages = build_stage_pools(records)
    dev = load_puzzle_pool(dev_pool_path) if dev_pool_path else []
    return AdaptiveCurriculum(
        stages, dev, regular_start_fens=regular_start_fens, fraction=fraction,
    )


@torch.inference_mode()
def evaluate_dev_puzzles(
    model: torch.nn.Module,
    device: torch.device,
    puzzles: list[dict],
    max_puzzles: int = 64,
) -> dict:
    """Fast deterministic dev check (first/full solver line, no final holdout)."""
    from .encoding import encode_board, index_to_action, legal_mask
    from .selfplay import NetPolicy

    limit = max(1, int(max_puzzles))
    if len(puzzles) > limit:
        selected = sorted(
            puzzles,
            key=lambda rec: hashlib.sha256(
                f"{rec.get('puzzle_id', '')}|{rec.get('fen_after_setup', '')}".encode()
            ).hexdigest(),
        )[:limit]
    else:
        selected = list(puzzles)
    if not selected:
        return {"solved": 0, "total": 0, "solve_rate": 0.0, "puzzles": []}
    policy = NetPolicy(model, device)
    solved = 0
    details: list[dict] = []
    counted = 0
    for rec in selected:
        fen = rec.get("fen_after_setup")
        user_moves = list(rec.get("user_moves") or [])
        opponent_replies = list(rec.get("opponent_replies") or [])
        if not fen or not user_moves:
            continue
        try:
            board = chess.Board(fen)
        except Exception:
            continue
        ok = True
        reason = "solved"
        for move_idx, expected_uci in enumerate(user_moves):
            if board.is_game_over():
                ok = board.is_checkmate()
                reason = "terminal_before_move" if not ok else "solved"
                break
            legal = list(board.legal_moves)
            if not legal:
                ok = False
                reason = "no_legal_move"
                break
            state = encode_board(board)[None, ...].astype(np.float32)
            mask = legal_mask(legal)[None, ...]
            actions, _, _ = policy.act_batch(state, mask, sample=False, argmax=True)
            chosen = index_to_action(int(actions[0]))
            if not board.is_legal(chosen):
                ok = False
                reason = "illegal"
                break
            try:
                expected = chess.Move.from_uci(expected_uci)
            except Exception:
                ok = False
                reason = "invalid_reference_move"
                break
            board.push(chosen)
            if board.is_checkmate():
                ok = True
                reason = "checkmate"
                break
            if chosen != expected:
                ok = False
                reason = "wrong_move"
                break
            if move_idx < len(opponent_replies):
                try:
                    reply = chess.Move.from_uci(opponent_replies[move_idx])
                except Exception:
                    break
                if not board.is_legal(reply):
                    ok = False
                    reason = "invalid_reference_reply"
                    break
                board.push(reply)
        counted += 1
        if ok:
            solved += 1
        details.append({"puzzle_id": rec.get("puzzle_id"), "solved": ok, "reason": reason})
    total = counted
    return {
        "solved": solved,
        "total": total,
        "solve_rate": solved / total if total else 0.0,
        "puzzles": details[-20:],
    }


__all__ = [
    "STAGE0_MOTIFS", "STAGE1_MOTIFS", "DEFAULT_ADVANCE_RATE",
    "DEFAULT_REGRESSION_RATE", "DEFAULT_ADVANCE_CHECKS",
    "CurriculumState", "AdaptiveCurriculum", "canonical_fen4",
    "load_puzzle_pool", "build_stage_pools", "load_curriculum",
    "regular_control_mix", "evaluate_dev_puzzles",
]
