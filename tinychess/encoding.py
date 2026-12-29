"""State encoding and action indexing for the neural network."""

from __future__ import annotations

import numpy as np

from .rules import (
    BISHOP, BLACK, KNIGHT, PAWN, QUEEN, ROOK, WHITE,
    Move, Position, legal_moves,
)

NUM_SQUARES = 16
NUM_PIECE_TYPES = 6
ACTION_SIZE = NUM_SQUARES * NUM_SQUARES * 5  # 1280
# promotion slot: 0 none, 1 queen, 2 rook, 3 knight, 4 bishop
PROMO_TO_IDX = {0: 0, QUEEN: 1, ROOK: 2, KNIGHT: 3, BISHOP: 4}
IDX_TO_PROMO = (0, QUEEN, ROOK, KNIGHT, BISHOP)
STATE_CHANNELS = 15  # 12 piece planes + side to move + halfmove clock + repetition


def action_index(move: Move) -> int:
    frm, to, promo = move
    return ((frm * NUM_SQUARES + to) * 5) + PROMO_TO_IDX[promo]


def index_to_action(index: int) -> Move:
    promo_idx = index % 5
    rest = index // 5
    to = rest % NUM_SQUARES
    frm = rest // NUM_SQUARES
    return (frm, to, IDX_TO_PROMO[promo_idx])


def encode_position(pos: Position, repetition_count: int = 1) -> np.ndarray:
    """Encode a position as (15, 4, 4) float32, rank 4 at row 0."""
    x = np.zeros((STATE_CHANNELS, 4, 4), dtype=np.float32)
    for sq, piece in enumerate(pos.board):
        if piece == 0:
            continue
        ptype = abs(piece) - 1  # 0..5
        plane = ptype if piece > 0 else NUM_PIECE_TYPES + ptype
        rank, file = divmod(sq, 4)
        x[plane, 3 - rank, file] = 1.0
    # side to move: 1 for black, 0 for white
    x[12, :, :] = 1.0 if pos.turn == BLACK else 0.0
    x[13, :, :] = min(pos.halfmove, 100) / 100.0
    x[14, :, :] = min(max(repetition_count - 1, 0), 2) / 2.0
    return x


def legal_mask(moves: list[Move]) -> np.ndarray:
    mask = np.zeros(ACTION_SIZE, dtype=bool)
    for m in moves:
        mask[action_index(m)] = True
    return mask


def legal_moves_and_mask(pos: Position) -> tuple[list[Move], np.ndarray]:
    moves = legal_moves(pos)
    return moves, legal_mask(moves)


def mask_to_bytes(mask: np.ndarray) -> bytes:
    return np.packbits(mask.astype(np.uint8)).tobytes()


def mask_from_bytes(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:ACTION_SIZE].astype(bool)


__all__ = [
    "ACTION_SIZE", "STATE_CHANNELS", "action_index", "index_to_action",
    "encode_position", "legal_mask", "legal_moves_and_mask",
]
