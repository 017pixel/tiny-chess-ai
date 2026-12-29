"""State encoding and move indexing for standard 8x8 chess."""

from __future__ import annotations

import chess
import numpy as np

NUM_SQUARES = 64
ACTION_SIZE = NUM_SQUARES * NUM_SQUARES * 5  # from, to, promotion slot
STATE_CHANNELS = 20  # 12 pieces + 4 castling + ep + side + halfmove + repetition

PROMO_TO_IDX = {None: 0, chess.QUEEN: 1, chess.ROOK: 2, chess.BISHOP: 3, chess.KNIGHT: 4}
IDX_TO_PROMO = (None, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
PIECE_ORDER = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
PIECE_TO_PLANE = {piece: idx for idx, piece in enumerate(PIECE_ORDER)}


def action_index(move: chess.Move) -> int:
    promo_idx = PROMO_TO_IDX.get(move.promotion, 0)
    return ((move.from_square * NUM_SQUARES + move.to_square) * 5) + promo_idx


def index_to_action(index: int) -> chess.Move:
    promo_idx = index % 5
    rest = index // 5
    to_squad = rest % NUM_SQUARES
    from_squad = rest // NUM_SQUARES
    return chess.Move(from_squad, to_squad, promotion=IDX_TO_PROMO[promo_idx])


def repetition_flag(board: chess.Board) -> float:
    if len(board.move_stack) < 4:
        return 0.0
    if board.is_repetition(3):
        return 1.0
    if board.is_repetition(2):
        return 0.5
    return 0.0


def encode_board(board: chess.Board, repetition_count: float | None = None) -> np.ndarray:
    """Encode a python-chess board as (20, 8, 8) float32; rank 8 is row 0."""
    x = np.zeros((STATE_CHANNELS, 8, 8), dtype=np.float32)
    for sq, piece in board.piece_map().items():
        plane = PIECE_TO_PLANE[piece.piece_type] + (0 if piece.color == chess.WHITE else 6)
        rank = chess.square_rank(sq)
        file = chess.square_file(sq)
        x[plane, 7 - rank, file] = 1.0
    rights = (
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    )
    for i, has_right in enumerate(rights):
        if has_right:
            x[12 + i, :, :] = 1.0
    if board.ep_square is not None:
        rank = chess.square_rank(board.ep_square)
        file = chess.square_file(board.ep_square)
        x[16, 7 - rank, file] = 1.0
    if board.turn == chess.BLACK:
        x[17, :, :] = 1.0
    x[18, :, :] = min(board.halfmove_clock, 100) / 100.0
    flag = repetition_flag(board) if repetition_count is None else float(repetition_count)
    x[19, :, :] = min(max(flag, 0.0), 1.0)
    return x


def legal_mask(moves: list[chess.Move]) -> np.ndarray:
    mask = np.zeros(ACTION_SIZE, dtype=bool)
    for move in moves:
        mask[action_index(move)] = True
    return mask


def legal_moves_and_mask(board: chess.Board) -> tuple[list[chess.Move], np.ndarray]:
    moves = list(board.legal_moves)
    return moves, legal_mask(moves)


def mask_to_bytes(mask: np.ndarray) -> bytes:
    return np.packbits(mask.astype(np.uint8)).tobytes()


def mask_from_bytes(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:ACTION_SIZE].astype(bool)


__all__ = [
    "NUM_SQUARES", "ACTION_SIZE", "STATE_CHANNELS", "action_index", "index_to_action",
    "encode_board", "repetition_flag", "legal_mask", "legal_moves_and_mask",
    "mask_to_bytes", "mask_from_bytes",
]
