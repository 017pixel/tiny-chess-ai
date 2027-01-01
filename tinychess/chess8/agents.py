"""Fixed baseline opponents for 8x8 chess: random, material-greedy, shallow minimax."""

from __future__ import annotations

import math
import random
from typing import Optional

import chess

from .rules import PIECE_VALUES


def _piece_value(piece_type: int) -> float:
    return float(PIECE_VALUES.get(piece_type, 0))


def evaluate_board(board: chess.Board) -> float:
    """Static evaluation from the side-to-move perspective (negamax convention).

    Positive values are good for the side whose turn it is; the material
    difference is computed from White's view and negated for Black to move.
    """
    if board.is_checkmate():
        return -100000.0 if board.turn == chess.WHITE else 100000.0
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0
    score = 0.0
    for piece_type, value in PIECE_VALUES.items():
        if value <= 0:
            continue
        white_count = len(board.pieces(piece_type, chess.WHITE))
        black_count = len(board.pieces(piece_type, chess.BLACK))
        score += value * (white_count - black_count)
    # Small center and development bonus for knights/bishops/queens.
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None or piece.piece_type == chess.KING or piece.piece_type == chess.PAWN:
            continue
        file = chess.square_file(sq)
        rank = chess.square_rank(sq)
        centrality = 3.5 - (abs(file - 3.5) + abs(rank - 3.5)) / 2.0
        sign = 1.0 if piece.color == chess.WHITE else -1.0
        score += sign * centrality * 0.04
    return score if board.turn == chess.WHITE else -score


def _move_order_key(board: chess.Board, move: chess.Move) -> float:
    score = 0.0
    if board.is_en_passant(move):
        score += 10.0 + PIECE_VALUES[chess.PAWN]
    else:
        target = board.piece_at(move.to_square)
        if target is not None:
            score += 10.0 + PIECE_VALUES[target.piece_type]
    if move.promotion:
        score += PIECE_VALUES[move.promotion] * 0.5
    if board.gives_check(move):
        score += 1.0
    return score


def negamax(
    board: chess.Board,
    depth: int,
    alpha: float = -math.inf,
    beta: float = math.inf,
    ply: int = 0,
) -> float:
    moves = list(board.legal_moves)
    if not moves:
        if board.is_check():
            return -100000.0 + ply
        return 0.0
    if depth <= 0:
        return evaluate_board(board)
    moves.sort(key=lambda m: _move_order_key(board, m), reverse=True)
    best = -math.inf
    for move in moves:
        board.push(move)
        value = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        board.pop()
        if value > best:
            best = value
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def minimax_best_move(board: chess.Board, depth: int, rng: Optional[random.Random] = None) -> chess.Move:
    moves = list(board.legal_moves)
    if not moves:
        raise ValueError("no legal moves")
    rng = rng or random.Random(0)
    ordered = list(moves)
    rng.shuffle(ordered)
    ordered.sort(key=lambda m: _move_order_key(board, m), reverse=True)
    best_value = -math.inf
    best_moves: list[chess.Move] = []
    alpha = -math.inf
    for move in ordered:
        board.push(move)
        value = -negamax(board, depth - 1, -math.inf, -alpha, 1)
        board.pop()
        if value > best_value + 1e-9:
            best_value = value
            best_moves = [move]
            alpha = max(alpha, value)
        elif abs(value - best_value) <= 1e-9:
            best_moves.append(move)
    return rng.choice(best_moves)


class RandomAgent:
    name = "random"

    def choose(self, board: chess.Board, rng: random.Random) -> chess.Move:
        moves = list(board.legal_moves)
        if not moves:
            raise ValueError("no legal moves")
        return rng.choice(moves)


class GreedyAgent:
    """One-ply material greed with promotion and check bonuses."""

    name = "greedy"

    def choose(self, board: chess.Board, rng: random.Random) -> chess.Move:
        moves = list(board.legal_moves)
        if not moves:
            raise ValueError("no legal moves")
        best_score = -math.inf
        best: list[chess.Move] = []
        for move in moves:
            score = 0.0
            if board.is_en_passant(move):
                score += PIECE_VALUES[chess.PAWN] * 10.0
            else:
                captured = board.piece_at(move.to_square)
                if captured is not None:
                    score += PIECE_VALUES[captured.piece_type] * 10.0
            if move.promotion:
                score += (PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN]) * 8.0
            if board.gives_check(move):
                score += 2.0
            score += rng.random() * 0.01
            if score > best_score:
                best_score = score
                best = [move]
            elif score == best_score:
                best.append(move)
        return rng.choice(best)


class MinimaxAgent:
    def __init__(self, depth: int):
        self.depth = depth
        self.name = f"minimax_d{depth}"

    def choose(self, board: chess.Board, rng: random.Random) -> chess.Move:
        return minimax_best_move(board, self.depth, rng)


def baseline_agent(name: str):
    if name == "random":
        return RandomAgent()
    if name == "greedy":
        return GreedyAgent()
    if name.startswith("minimax_d"):
        return MinimaxAgent(int(name.split("d")[1]))
    raise KeyError(name)


__all__ = [
    "evaluate_board", "negamax", "minimax_best_move", "RandomAgent", "GreedyAgent",
    "MinimaxAgent", "baseline_agent",
]
