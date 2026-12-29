"""Rules and board helpers for standard 8x8 chess via python-chess."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import chess

WHITE = 0
BLACK = 1

PIECE_VALUES = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}
PIECE_LETTERS = {
    chess.PAWN: "P", chess.KNIGHT: "N", chess.BISHOP: "B",
    chess.ROOK: "R", chess.QUEEN: "Q", chess.KING: "K",
}
FILES = "abcdefgh"

TERMINATION_LABELS = {
    "checkmate": "checkmate",
    "stalemate": "stalemate",
    "insufficient": "insufficient",
    "fifty_move": "fifty_move",
    "seventyfive_move": "seventyfive_move",
    "threefold": "threefold",
    "fivefold": "fivefold",
    "ply_cap": "ply_cap",
}


@dataclass
class Terminal:
    result: str
    winner: Optional[int]
    reason: str


def color_index(color: bool) -> int:
    return WHITE if color == chess.WHITE else BLACK


def new_board() -> chess.Board:
    return chess.Board()


def initial_board() -> chess.Board:
    return chess.Board()


def board_to_strings(board: chess.Board) -> list[str]:
    """64 entries indexed like python-chess squares (a1=0 ... h8=63)."""
    out: list[str] = []
    for sq in range(64):
        piece = board.piece_at(sq)
        out.append(piece.symbol() if piece is not None else "")
    return out


def square_name(sq: int) -> str:
    return chess.square_name(sq)


def parse_uci(text: str) -> chess.Move:
    text = (text or "").strip().lower()
    try:
        move = chess.Move.from_uci(text)
    except ValueError as exc:
        raise ValueError(f"invalid move: {text!r}") from exc
    if move.from_square < 0 or move.to_square < 0:
        raise ValueError(f"invalid move: {text!r}")
    return move


def move_to_uci(move: chess.Move) -> str:
    return move.uci()


def captured_piece_type(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return chess.PAWN
    piece = board.piece_at(move.to_square)
    return piece.piece_type if piece is not None else 0


def terminal_for(board: chess.Board, max_plies: int = 0) -> Optional[Terminal]:
    """Terminal state using the complete rules of standard chess."""
    if board.is_checkmate():
        winner = BLACK if board.turn == chess.WHITE else WHITE
        result = "0-1" if winner == BLACK else "1-0"
        return Terminal(result, winner, "checkmate")
    if board.is_stalemate():
        return Terminal("1/2-1/2", None, "stalemate")
    if board.is_insufficient_material():
        return Terminal("1/2-1/2", None, "insufficient")
    if board.is_fifty_moves():
        return Terminal("1/2-1/2", None, "fifty_move")
    if board.is_repetition(3):
        return Terminal("1/2-1/2", None, "threefold")
    if board.is_seventyfive_moves():
        return Terminal("1/2-1/2", None, "seventyfive_move")
    if board.is_fivefold_repetition():
        return Terminal("1/2-1/2", None, "fivefold")
    if max_plies and len(board.move_stack) >= int(max_plies):
        return Terminal("1/2-1/2", None, "ply_cap")
    return None


def replay(moves_uci: Iterable[str], max_plies: int = 0) -> tuple[chess.Board, Optional[Terminal]]:
    board = chess.Board()
    for idx, uci in enumerate(moves_uci):
        move = parse_uci(uci) if isinstance(uci, str) else uci
        if not board.is_legal(move):
            raise ValueError(f"illegal move {move.uci()} at ply {idx + 1}")
        board.push(move)
    return board, terminal_for(board, max_plies=max_plies)


def move_notation(board_before: chess.Board, move: chess.Move) -> dict:
    """SAN and flags computed before pushing the move onto the board."""
    capture = board_before.is_capture(move)
    notation = board_before.san(move)
    board_before.push(move)
    check = board_before.is_check()
    mate = board_before.is_checkmate()
    board_before.pop()
    return {
        "uci": move.uci(),
        "notation": notation,
        "capture": capture,
        "check": check,
        "mate": mate,
    }


__all__ = [
    "WHITE", "BLACK", "PIECE_VALUES", "PIECE_LETTERS", "FILES", "Terminal",
    "color_index", "new_board", "initial_board", "board_to_strings", "square_name",
    "parse_uci", "move_to_uci", "captured_piece_type", "terminal_for", "replay",
    "move_notation",
]
