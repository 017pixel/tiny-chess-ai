"""Stockfish reference engine for 8x8 evaluation, tactical tests and human feedback.

The engine is optional at import time: the rest of the project runs without
it, but benchmarks, the tactical holdout suite and human-game analysis use it
when a Stockfish binary is available (``/usr/games/stockfish`` by default).
Analysis is bounded (single thread, small hash, depth/time limit) so it can
run on the same machine as the training service without starving it.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Optional

import chess
import chess.engine

MATE_SCORE = 100_000
STOCKFISH_CANDIDATES = (
    os.environ.get("TINYCHESS_STOCKFISH", ""),
    shutil.which("stockfish") or "",
    "/usr/games/stockfish",
    "/usr/local/bin/stockfish",
)


def find_stockfish() -> Optional[str]:
    for candidate in STOCKFISH_CANDIDATES:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def stockfish_available() -> bool:
    return find_stockfish() is not None


class ReferenceEngine:
    """Thin, deterministic wrapper around python-chess' UCI engine protocol."""

    def __init__(
        self,
        path: Optional[str] = None,
        depth: int = 8,
        time_limit: float = 0.08,
        threads: int = 1,
        hash_mb: int = 64,
    ):
        engine_path = path or find_stockfish()
        if not engine_path:
            raise RuntimeError("Stockfish wurde nicht gefunden.")
        self.path = engine_path
        self.depth = int(depth)
        self.time_limit = float(time_limit)
        self.engine = chess.engine.SimpleEngine.popen_uci(engine_path)
        try:
            self.engine.configure({"Threads": max(1, int(threads)), "Hash": max(8, int(hash_mb))})
        except Exception:  # pragma: no cover - option names differ across builds
            pass

    def close(self) -> None:
        try:
            self.engine.quit()
        except Exception:  # pragma: no cover
            pass

    def __enter__(self) -> "ReferenceEngine":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _limit(self, depth: Optional[int], time_limit: Optional[float]) -> chess.engine.Limit:
        if time_limit is not None and time_limit > 0:
            return chess.engine.Limit(time=float(time_limit))
        return chess.engine.Limit(depth=int(depth or self.depth))

    def analyse(
        self,
        board: chess.Board,
        depth: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> dict:
        """Analyse one position; scores are centipawns from side-to-move view."""
        work = board.copy(stack=False)
        info = self.engine.analyse(work, self._limit(depth, time_limit))
        score_obj = info["score"]
        pov = score_obj.pov(work.turn) if score_obj is not None else None
        cp = pov.score(mate_score=MATE_SCORE) if pov is not None else 0
        mate = pov.mate() if pov is not None else None
        pv = [m.uci() for m in info.get("pv", [])]
        best = pv[0] if pv else None
        return {
            "best_move": best,
            "score": int(cp) if cp is not None else 0,
            "mate": int(mate) if mate is not None else None,
            "pv": pv,
            "depth": int(info.get("depth", 0) or 0),
            "nodes": int(info.get("nodes", 0) or 0),
        }

    def best_move(self, board: chess.Board) -> chess.Move:
        result = self.engine.play(board.copy(stack=False), self._limit(self.depth, self.time_limit))
        if result.move is None:
            raise RuntimeError("Stockfish found no legal move")
        return result.move


def _score_for_human(cp: int, mate: Optional[int]) -> int:
    """Clamp mate scores so cp-loss arithmetic stays sane and monotonic."""
    if mate is not None:
        sign = 1 if mate > 0 else -1
        magnitude = 20_000 - min(abs(mate), 100) * 10
        return sign * magnitude
    return max(-10_000, min(10_000, int(cp)))


def analyse_human_game(
    moves_uci: list[str],
    human_color: int,
    engine: ReferenceEngine,
    *,
    holdout_every: int = 5,
    game_seed: int = 0,
) -> dict:
    """Analyse every human move of a finished game with Stockfish.

    Returns a dict with ``positions`` (one entry per human move) and summary
    stats.  Positions are split deterministically into training and holdout
    rows so the training effect can be measured on unseen moves.
    """
    board = chess.Board()
    positions: list[dict] = []
    human_white = int(human_color) == 0
    seed = int(game_seed)
    for ply, uci in enumerate(moves_uci):
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            break
        if not board.is_legal(move):
            break
        mover_is_human = (board.turn == chess.WHITE) == human_white
        if mover_is_human:
            before_analysis = engine.analyse(board)
            human_san = board.san(move)
            best_uci = before_analysis["best_move"]
            best_san = None
            if best_uci:
                try:
                    best_san = board.san(chess.Move.from_uci(best_uci))
                except ValueError:
                    best_san = best_uci
            fen_before = board.fen()
            board_before = board.copy(stack=False)
            board.push(move)
            after_analysis = engine.analyse(board)
            score_before = _score_for_human(before_analysis["score"], before_analysis["mate"])
            # After the human move it is the opponent's turn; negate the score.
            score_after = -_score_for_human(after_analysis["score"], after_analysis["mate"])
            loss = max(0, score_before - score_after)
            if not best_uci or move.uci() == best_uci or loss <= 10:
                quality = "best"
            elif loss < 50:
                quality = "good"
            elif loss < 100:
                quality = "inaccuracy"
            elif loss < 250:
                quality = "mistake"
            else:
                quality = "blunder"
            motifs = sorted(_human_motifs(board_before, move, board, before_analysis, loss, best_uci, human_white))
            non_pawn = sum(
                1 for p in board_before.piece_map().values()
                if p.piece_type not in (chess.PAWN, chess.KING)
            )
            queens_on_board = any(
                p.piece_type == chess.QUEEN for p in board_before.piece_map().values()
            )
            if board_before.fullmove_number <= 10 and non_pawn >= 12:
                phase = "opening"
            elif non_pawn <= 5 or not queens_on_board:
                phase = "endgame"
            else:
                phase = "middlegame"
            is_holdout = holdout_every > 0 and ((ply * 2654435761 + seed * 97) % holdout_every == 0)
            positions.append({
                "ply": ply,
                "fen": fen_before,
                "side_to_move": 0 if human_white else 1,
                "human_move": move.uci(),
                "human_san": human_san,
                "best_move": best_uci or move.uci(),
                "best_san": best_san or human_san,
                "score_before": score_before,
                "score_after": score_after,
                "cp_loss": int(loss),
                "quality": quality,
                "tags": motifs,
                "phase": phase,
                "is_holdout": bool(is_holdout),
            })
        else:
            board.push(move)
    # Ensure a small game still has at least one holdout position for reporting.
    if positions and holdout_every > 0 and not any(p["is_holdout"] for p in positions) and len(positions) >= 4:
        positions[-1]["is_holdout"] = True
    losses = [p["cp_loss"] for p in positions]
    qualities: dict[str, int] = {}
    tags: dict[str, int] = {}
    for p in positions:
        qualities[p["quality"]] = qualities.get(p["quality"], 0) + 1
        for tag in p["tags"]:
            tags[tag] = tags.get(tag, 0) + 1
    return {
        "positions": positions,
        "summary": {
            "human_moves": len(positions),
            "mean_cp_loss": round(sum(losses) / len(losses), 1) if losses else 0.0,
            "best_moves": qualities.get("best", 0),
            "blunders": qualities.get("blunder", 0),
            "mistakes": qualities.get("mistake", 0),
            "inaccuracies": qualities.get("inaccuracy", 0),
            "qualities": qualities,
            "tags": tags,
            "train_positions": sum(1 for p in positions if not p["is_holdout"]),
            "holdout_positions": sum(1 for p in positions if p["is_holdout"]),
        },
    }


def _human_motifs(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    before_analysis: dict,
    loss: int,
    best_uci: Optional[str],
    human_white: bool,
) -> set[str]:
    from .rewards import CHESS8_VALUES, move_motifs

    motifs: set[str] = set()
    gives_check = board_after.is_check()
    after_moves = len(list(board_after.legal_moves))
    human_motifs = move_motifs(board_before, move, board_after, gives_check, after_moves)
    motifs.update(human_motifs)
    if loss >= 100:
        motifs.add("error")
    if loss >= 250:
        motifs.add("blunder")
    # Queen lost to a cheaper attacker / left en prise.
    moved_piece = board_before.piece_at(move.from_square)
    if moved_piece is not None and moved_piece.piece_type == chess.QUEEN and loss >= 150:
        attackers = board_after.attackers(not human_white, move.to_square)
        if attackers and any(
            board_after.piece_at(a) is not None and CHESS8_VALUES[board_after.piece_at(a).piece_type] < 9.0
            for a in attackers
        ):
            motifs.add("hanging_queen")
    # Any valuable own piece left en prise after the move.
    enemy = not human_white
    for sq, piece in board_after.piece_map().items():
        if piece.color != human_white or piece.piece_type in (chess.KING, chess.PAWN):
            continue
        if piece.piece_type == chess.QUEEN and loss < 150:
            continue
        attackers = board_after.attackers(enemy, sq)
        if not attackers:
            continue
        defenders = board_after.attackers(human_white, sq)
        min_att = min(
            CHESS8_VALUES[board_after.piece_at(a).piece_type]
            for a in attackers
            if board_after.piece_at(a) is not None
        )
        if not defenders or min_att < CHESS8_VALUES[piece.piece_type]:
            if loss >= 100:
                motifs.add("hanging_piece")
            break
    if best_uci and loss >= 50:
        best_move = chess.Move.from_uci(best_uci)
        if best_move != move:
            if board_before.is_capture(best_move):
                motifs.add("missed_capture")
            b2 = board_before.copy(stack=False)
            b2.push(best_move)
            if b2.is_check():
                motifs.add("missed_check")
            if b2.is_checkmate():
                motifs.add("missed_mate")
            best_motifs = move_motifs(board_before, best_move, b2, b2.is_check(), len(list(b2.legal_moves)))
            if "fork" in best_motifs and "fork" not in human_motifs:
                motifs.add("missed_fork")
            if "pin" in best_motifs and "pin" not in human_motifs:
                motifs.add("missed_pin")
    if before_analysis.get("mate") is not None and before_analysis["mate"] > 0 and loss >= 100:
        motifs.add("missed_mate")
    return motifs


__all__ = [
    "MATE_SCORE", "find_stockfish", "stockfish_available", "ReferenceEngine",
    "analyse_human_game", "_score_for_human",
]
