"""Reference solver for the Tiny Chess start position.

Uses iterative deepening alpha-beta with a transposition table and exact
repetition detection along the current path. It reports either a forced mate
or the best depth-limited value reached within the time budget. A completed
iteration without a forced mate is a strong reference, not a proof of the
game-theoretic value unless the full tree fit into the iteration.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict
from typing import Optional

from .agents import evaluate
from .rules import (
    GameState, Move, Position, apply_move, in_check, legal_moves, move_to_uci,
    new_game,
)

MATE = 100000.0


@dataclass
class SolveResult:
    depth_reached: int
    score: float
    value: str           # "white_win", "black_win", "draw", or "unresolved"
    mate_in: Optional[int]
    best_move: Optional[str]
    pv: list[str]
    nodes: int
    elapsed_s: float
    completed_iteration: bool
    note: str

    def to_dict(self) -> dict:
        return asdict(self)


class _Timeout(Exception):
    pass


def _order(pos: Position, move: Move) -> float:
    frm, to, promo = move
    captured = pos.board[to]
    score = 0.0
    if captured != 0:
        score += 20.0 + (9 if abs(captured) == 4 else 0) + abs(captured)
    if promo:
        score += 5.0
    return score


class Solver:
    def __init__(self, time_limit: float = 60.0, max_depth: int = 32, use_tt: bool = True):
        self.time_limit = time_limit
        self.max_depth = max_depth
        self.use_tt = use_tt
        self.tt: dict = {}
        self.nodes = 0
        self.deadline = 0.0
        self.root_history: list[tuple] = []
        self.pv_table: dict = {}
        self.start = time.monotonic()

    def _check_time(self) -> None:
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.monotonic() > self.deadline:
            raise _Timeout

    def _negamax(self, pos: Position, depth: int, alpha: float, beta: float, ply: int,
                 path: tuple) -> float:
        self._check_time()
        moves = legal_moves(pos)
        if not moves:
            return (-MATE + ply) if in_check(pos) else 0.0
        if len(path) >= 200 or pos.halfmove >= 100:
            return 0.0
        # Repetition along the current path: draw.
        count = 1
        for h in path[:-1]:
            if h == (pos.board, pos.turn):
                count += 1
        if count >= 3:
            return 0.0
        if depth <= 0:
            return evaluate(pos) * 0.01  # small, safely below mate scores

        key = (pos.board, pos.turn)
        alpha_orig = alpha
        tt_move = None
        if self.use_tt:
            entry = self.tt.get(key)
            if entry is not None:
                e_depth, e_flag, e_score, e_move = entry
                if e_depth >= depth:
                    if e_flag == 0:
                        return e_score
                    if e_flag == 1 and e_score >= beta:
                        return e_score
                    if e_flag == -1 and e_score <= alpha:
                        return e_score
                tt_move = e_move

        ordered = sorted(moves, key=lambda m: _order(pos, m), reverse=True)
        if tt_move is not None and tt_move in ordered:
            ordered.remove(tt_move)
            ordered.insert(0, tt_move)

        best = -math.inf
        best_move = None
        for move in ordered:
            child = apply_move(pos, move)
            new_path = path + ((child.board, child.turn),)
            score = -self._negamax(child, depth - 1, -beta, -alpha, ply + 1, new_path)
            if score > best:
                best = score
                best_move = move
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break

        if self.use_tt and best_move is not None:
            if best <= alpha_orig:
                flag = -1  # upper bound
            elif best >= beta:
                flag = 1   # lower bound
            else:
                flag = 0   # exact
            self.tt[key] = (depth, flag, best, best_move if flag == 0 else tt_move)
        if best_move is not None and (best > 0 or True):
            self.pv_table[key] = best_move
        return best

    def solve(self, game: Optional[GameState] = None) -> SolveResult:
        game = game or new_game()
        self.nodes = 0
        self.start = time.monotonic()
        self.deadline = self.start + self.time_limit
        self.tt = {}
        self.pv_table = {}
        root = game.pos
        path = tuple(game.history)
        # seed path with the actual current history (keys)
        path = tuple(game.history)
        best_result: Optional[SolveResult] = None
        depth_reached = 0
        completed = False
        aborted = False

        # Quick terminal check
        moves = legal_moves(root)
        if not moves:
            return SolveResult(0, 0.0, "draw", None, None, [], self.nodes,
                               time.monotonic() - self.start, True, "start position terminal")

        for depth in range(1, self.max_depth + 1):
            try:
                best_score = -math.inf
                best_move: Optional[Move] = None
                ordered = sorted(moves, key=lambda m: _order(root, m), reverse=True)
                alpha = -math.inf
                for move in ordered:
                    child = apply_move(root, move)
                    new_path = path + ((child.board, child.turn),)
                    score = -self._negamax(child, depth - 1, -math.inf, -alpha, 1, new_path)
                    if score > best_score:
                        best_score = score
                        best_move = move
                    alpha = max(alpha, score)
                depth_reached = depth
                completed = True
                mate_in = None
                if best_score > MATE - 1000:
                    # mate in ceil(best_score - MATE + ply)/2 full moves; report plies
                    mate_in = int(round(MATE - best_score)) // 2 + 1
                    value = "white_win"
                elif best_score < -MATE + 1000:
                    mate_in = int(round(MATE + best_score)) // 2 + 1
                    value = "black_win"
                else:
                    value = "unresolved"
                pv: list[str] = []
                if best_move is not None:
                    pv.append(move_to_uci(best_move))
                    # follow pv table
                    cur_pos = apply_move(root, best_move)
                    seen = {root.board}
                    while len(pv) < 40:
                        m = self.pv_table.get((cur_pos.board, cur_pos.turn))
                        if m is None:
                            break
                        pv.append(move_to_uci(m))
                        cur_pos = apply_move(cur_pos, m)
                        if cur_pos.board in seen:
                            break
                        seen.add(cur_pos.board)
                note = "full iteration complete"
                if value in ("white_win", "black_win"):
                    note = "forced mate found"
                best_result = SolveResult(
                    depth_reached=depth,
                    score=round(best_score, 4),
                    value=value,
                    mate_in=mate_in,
                    best_move=move_to_uci(best_move) if best_move else None,
                    pv=pv,
                    nodes=self.nodes,
                    elapsed_s=round(time.monotonic() - self.start, 3),
                    completed_iteration=True,
                    note=note,
                )
                if value in ("white_win", "black_win"):
                    break
            except _Timeout:
                aborted = True
                break

        if best_result is not None:
            if aborted:
                best_result.note += " (next depth timed out)"
            best_result.nodes = self.nodes
            best_result.elapsed_s = round(time.monotonic() - self.start, 3)
            return best_result
        return SolveResult(
            depth_reached=0, score=0.0, value="unresolved", mate_in=None, best_move=None,
            pv=[], nodes=self.nodes, elapsed_s=round(time.monotonic() - self.start, 3),
            completed_iteration=False, note="time budget exceeded before depth 1",
        )


__all__ = ["SolveResult", "Solver", "MATE"]
