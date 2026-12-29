"""Fixed baseline opponents and alpha-beta minimax."""

from __future__ import annotations

import math
import random
from typing import Optional

from .rules import (
    BLACK, EMPTY, KING, KNIGHT, PAWN, PIECE_VALUES, QUEEN, ROOK, WHITE,
    GameState, Move, Position, apply_move, in_check, legal_moves,
)

CENTER = frozenset((5, 6, 9, 10))  # b2, c2, b3, c3


def evaluate(pos: Position) -> float:
    """Static evaluation in White's perspective (positive = good for White)."""
    score = 0.0
    for sq, piece in enumerate(pos.board):
        if piece == 0:
            continue
        color = WHITE if piece > 0 else BLACK
        ptype = abs(piece)
        sign = 1.0 if color == WHITE else -1.0
        val = PIECE_VALUES[ptype] / 21.0 * 10.0
        if ptype != PAWN and ptype != KING and sq in CENTER:
            val += 0.12
        if ptype == PAWN:
            rank = sq // 4
            advance = rank if color == WHITE else 3 - rank
            val += 0.06 * advance
        score += sign * val
    return score if pos.turn == WHITE else -score


def _move_order_key(pos: Position, move: Move) -> float:
    frm, to, promo = move
    captured = pos.board[to]
    score = 0.0
    if captured != 0:
        score += 10.0 + PIECE_VALUES[abs(captured)]
    if promo:
        score += PIECE_VALUES[promo] * 0.5
    if to in CENTER:
        score += 0.2
    return score


def negamax(
    pos: Position,
    depth: int,
    alpha: float = -math.inf,
    beta: float = math.inf,
    ply: int = 0,
    tt: Optional[dict] = None,
    use_tt: bool = True,
) -> float:
    """Alpha-beta negamax from the side-to-move perspective."""
    moves = legal_moves(pos)
    if not moves:
        return (-100000.0 + ply) if in_check(pos) else 0.0
    if depth <= 0:
        return evaluate(pos)

    key = None
    if use_tt and tt is not None:
        key = (pos.board, pos.turn)
        entry = tt.get(key)
        if entry is not None and entry[0] >= depth:
            return entry[1]

    moves.sort(key=lambda m: _move_order_key(pos, m), reverse=True)
    best = -math.inf
    alpha_orig = alpha
    for move in moves:
        child = apply_move(pos, move)
        value = -negamax(child, depth - 1, -beta, -alpha, ply + 1, tt, use_tt)
        if value > best:
            best = value
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    if use_tt and tt is not None and best < beta and best > alpha_orig:
        tt[key] = (depth, best)
    return best


def minimax_best_move(
    game: GameState,
    depth: int,
    rng: Optional[random.Random] = None,
    tt: Optional[dict] = None,
) -> Move:
    """Pick a move by alpha-beta minimax. Random tie-break keeps eval games varied."""
    moves = game.legal_moves()
    if not moves:
        raise ValueError("no legal moves")
    rng = rng or random.Random(0)
    ordered = list(moves)
    rng.shuffle(ordered)
    ordered.sort(key=lambda m: _move_order_key(game.pos, m), reverse=True)

    best_value = -math.inf
    best_moves: list[Move] = []
    alpha = -math.inf
    for move in ordered:
        child = apply_move(game.pos, move)
        value = -negamax(child, depth - 1, -math.inf, -alpha, 1, tt, True)
        if value > best_value + 1e-9:
            best_value = value
            best_moves = [move]
            alpha = max(alpha, value)
        elif abs(value - best_value) <= 1e-9:
            best_moves.append(move)
    return rng.choice(best_moves)


class RandomAgent:
    name = "random"

    def choose(self, game: GameState, rng: random.Random) -> Move:
        return rng.choice(game.legal_moves())


class GreedyAgent:
    """One-ply material greed with a tiny center/advance tie-break."""

    name = "greedy"

    def choose(self, game: GameState, rng: random.Random) -> Move:
        moves = game.legal_moves()
        pos = game.pos
        best_score = -math.inf
        best: list[Move] = []
        for move in moves:
            frm, to, promo = move
            captured = pos.board[to]
            moved = pos.board[frm]
            score = 0.0
            if captured != 0:
                score += PIECE_VALUES[abs(captured)] * 10.0
            if promo:
                score += (PIECE_VALUES[promo] - PIECE_VALUES[PAWN]) * 8.0
            if to in CENTER and abs(moved) != PAWN:
                score += 0.5
            if abs(moved) == PAWN:
                score += 0.1
            # small jitter for varied games
            score += rng.random() * 0.01
            if score > best_score:
                best_score = score
                best = [move]
            elif score == best_score:
                best.append(move)
        return rng.choice(best)


class MinimaxAgent:
    name = "minimax"

    def __init__(self, depth: int):
        self.depth = depth
        self.name = f"minimax_d{depth}"

    def choose(self, game: GameState, rng: random.Random, tt: Optional[dict] = None) -> Move:
        return minimax_best_move(game, self.depth, rng, tt)


def baseline_agent(name: str):
    if name == "random":
        return RandomAgent()
    if name == "greedy":
        return GreedyAgent()
    if name.startswith("minimax_d"):
        return MinimaxAgent(int(name.split("d")[1]))
    raise KeyError(name)


__all__ = [
    "evaluate", "negamax", "minimax_best_move", "RandomAgent", "GreedyAgent",
    "MinimaxAgent", "baseline_agent",
]
